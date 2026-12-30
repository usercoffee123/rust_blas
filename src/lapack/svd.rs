//! One-sided Jacobi singular value decomposition and least squares.

use super::{
    filled_workspace, resize_workspace,
    symmetric_eigen::{finite_hypot, tridiagonal_ql},
    LapackError, LapackReal, LapackScalar, QrWork,
};
use crate::{
    level3::gemm, matrix::matrix_dot_adjoint, Complex32, Complex64, GemmOptions, GemmWorkspace,
    MatrixMut, MatrixRef, MatrixScalar, Side, Transpose, Vector,
};

pub(crate) struct SvdWork<T> {
    jacobi: JacobiWork<T>,
    least_squares: LeastSquaresWork<T>,
}

impl<T> Default for SvdWork<T> {
    fn default() -> Self {
        Self {
            jacobi: JacobiWork {
                gram: Vec::new(),
                basis: Vec::new(),
                columns: Vec::new(),
                rotations: Vec::new(),
                norms: Vec::new(),
                order: Vec::new(),
            },
            least_squares: LeastSquaresWork {
                u: Vec::new(),
                vh: Vec::new(),
                b_scaled: Vec::new(),
                projected: Vec::new(),
                solution: Vec::new(),
                magnitudes: Vec::new(),
            },
        }
    }
}

struct JacobiWork<T> {
    gram: Vec<f64>,
    basis: Vec<T>,
    columns: Vec<T>,
    rotations: Vec<T>,
    norms: Vec<ColumnNorm>,
    order: Vec<usize>,
}

struct LeastSquaresWork<T> {
    u: Vec<T>,
    vh: Vec<T>,
    b_scaled: Vec<T>,
    projected: Vec<T>,
    solution: Vec<T>,
    magnitudes: Vec<ColumnNorm>,
}

/// A real or complex scalar supported by the singular value routines.
pub trait SvdScalar: LapackScalar<Real: LapackReal> {
    #[doc(hidden)]
    fn svd_norm(column: &[Self]) -> Self::Real;
    #[doc(hidden)]
    fn svd_inner(x: &[Self], y: &[Self]) -> Self {
        matrix_dot_adjoint(x, y)
    }
    #[doc(hidden)]
    fn svd_gram_inner(x: &[Self], y: &[Self]) -> f64 {
        Self::svd_inner(x, y).real().into()
    }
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
    fn svd_qr_with_gemm(
        a: MatrixMut<'_, Self>,
        tau: &mut [Self],
        _gemm: &mut GemmWorkspace,
    ) -> Result<(), LapackError> {
        Self::svd_qr(a, tau)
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
    ($ty:ty $(, $extra:item)?) => {
        impl SvdScalar for $ty {
            const SVD_TALL_QR: bool = true;
            $($extra)?

            #[cfg(all(feature = "x86", target_arch = "x86_64"))]
            #[inline]
            fn svd_inner(x: &[Self], y: &[Self]) -> Self {
                // Short rotations do not amortize the horizontal reduction.
                if x.len() < 256 {
                    return matrix_dot_adjoint(x, y);
                }
                #[cfg(feature = "openblas-bench")]
                if super::benchmark::force_portable() {
                    return matrix_dot_adjoint(x, y);
                }
                if let Some(cpu) = crate::backend::x86::detect() {
                    super::report_gemm_backend(crate::GemmBackend::Custom(cpu.name()));
                    return <Self as blas_rust_x86::Real>::dot(cpu, x, y);
                }
                matrix_dot_adjoint(x, y)
            }

            fn svd_qr(a: MatrixMut<'_, Self>, tau: &mut [Self]) -> Result<(), LapackError> {
                super::geqrf(a, tau)
            }

            fn svd_qr_with_gemm(
                a: MatrixMut<'_, Self>,
                tau: &mut [Self],
                gemm: &mut GemmWorkspace,
            ) -> Result<(), LapackError> {
                super::qr::geqrf_with_workspace(a, tau, &mut QrWork::default(), Some(gemm))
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
real!(
    f32,
    // Widen before multiplying. Even extreme finite FP32 inputs have
    // representable squares in FP64, and the Gram test needs the low bits.
    fn svd_gram_inner(x: &[Self], y: &[Self]) -> f64 {
        crate::simd::mixed_dot(0., x, y)
    }
);
real!(f64);

macro_rules! complex {
    ($ty:ty, $real:ty) => {
        impl SvdScalar for $ty {
            #[cfg(all(feature = "x86", target_arch = "x86_64"))]
            #[inline]
            fn svd_inner(x: &[Self], y: &[Self]) -> Self {
                if x.len() >= 16 {
                    #[cfg(feature = "openblas-bench")]
                    if super::benchmark::force_portable() {
                        return matrix_dot_adjoint(x, y);
                    }
                    if let Some(cpu) = crate::backend::x86::detect() {
                        super::report_gemm_backend(crate::GemmBackend::Custom(cpu.name()));
                        let [re, im] = <$real as blas_rust_x86::Real>::complex_dot(
                            cpu,
                            bytemuck::cast_slice(x),
                            bytemuck::cast_slice(y),
                            true,
                        );
                        // matrix_dot_adjoint conjugates the second operand.
                        return Self::new(re, -im);
                    }
                }
                matrix_dot_adjoint(x, y)
            }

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
    gesvd_with_workspace(a, singular, u, vh, &mut SvdWork::default(), None)
}

pub(crate) fn gesvd_with_workspace<T: SvdScalar>(
    a: MatrixRef<'_, T>,
    singular: &mut [T::Real],
    u: Option<MatrixMut<'_, T>>,
    vh: Option<MatrixMut<'_, T>>,
    scratch: &mut SvdWork<T>,
    gemm: Option<&mut GemmWorkspace>,
) -> Result<(), LapackError> {
    svd_with_magnitudes(a, singular, u, vh, &mut [], true, &mut scratch.jacobi, gemm)
}

fn svd_with_magnitudes<T: SvdScalar>(
    a: MatrixRef<'_, T>,
    singular: &mut [T::Real],
    u: Option<MatrixMut<'_, T>>,
    vh: Option<MatrixMut<'_, T>>,
    magnitudes: &mut [ColumnNorm],
    allow_tall_qr: bool,
    scratch: &mut JacobiWork<T>,
    gemm: Option<&mut GemmWorkspace>,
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

    if allow_tall_qr
        && T::SVD_TALL_QR
        && u.is_none()
        && vh.is_none()
        && magnitudes.is_empty()
        && (16..=GRAM_LIMIT).contains(&k)
        && m.max(n) <= 8 * k
        && try_gram_values(a, singular, &mut scratch.columns, &mut scratch.gram)?
    {
        return Ok(());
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
            return svd_tall_qr(a, singular, u, vh, magnitudes, scratch, gemm);
        }
    }

    let wide = n > m;
    let rows = m.max(n);
    let need_rotations = if wide { u.is_some() } else { vh.is_some() };
    let need_left = if wide { vh.is_some() } else { u.is_some() };
    let JacobiWork {
        gram: _,
        basis,
        columns,
        rotations,
        norms,
        order,
    } = scratch;
    let gram = !T::SVD_TALL_QR
        && magnitudes.is_empty()
        && (16..=COMPLEX_GRAM_LIMIT).contains(&k)
        && rows <= 4 * k;
    resize_matrix(columns, rows, k)?;
    if need_rotations || (gram && need_left) {
        resize_matrix(rotations, k, k)?;
    } else {
        rotations.clear();
    }
    read_columns(a, columns, rows, wide)?;
    resize_workspace(norms, k, ColumnNorm::ZERO)?;
    resize_workspace(order, k, 0_usize)?;
    if gram {
        resize_matrix(basis, k, k)?;
    }
    if gram && complex_gram(columns, rows, basis, norms, rotations) {
        if need_left {
            // Recover each normalized column of U as A v / sigma. Both
            // factors and the output are stored as contiguous columns.
            resize_matrix(basis, k, rows)?;
            let right = MatrixRef::new(rotations, k, k).expect("square right vectors");
            let input = MatrixRef::new(columns, k, rows).expect("transposed input");
            let out = MatrixMut::new(basis, k, rows).expect("transposed output");
            if let Some(workspace) = gemm {
                let backend = workspace
                    .mul_mat_into_with(right, input, out, GemmOptions::default())
                    .expect("SVD product dimensions agree");
                super::report_gemm_backend(backend);
            } else {
                crate::level3::gemm(
                    T::one(),
                    right,
                    Transpose::None,
                    input,
                    Transpose::None,
                    T::zero(),
                    out,
                )
                .expect("SVD product dimensions agree");
            }
            std::mem::swap(columns, basis);
            for (column, norm) in columns.chunks_exact_mut(rows).zip(norms.iter()) {
                let inverse = T::Real::from_f64(norm.to_f64().recip());
                for x in column {
                    *x = x.svd_scale(inverse);
                }
            }
        }
    } else {
        if need_rotations {
            rotations.fill(T::zero());
            for j in 0..k {
                rotations[j * k + j] = T::one();
            }
        } else {
            rotations.clear();
        }
        let ordinary_values =
            T::SVD_TALL_QR && !need_left && !need_rotations && (8..=64).contains(&k);
        if !ordinary_values || !diagonalize_values(columns, rows, norms) {
            if ordinary_values {
                read_columns(a, columns, rows, wide)?;
            }
            let min_subnormal =
                ColumnNorm::new((T::Real::minimum_normal() * T::Real::epsilon()).into());
            let deflation_limit = min_subnormal.multiply(ColumnNorm::new(0.5));
            diagonalize(columns, rows, rotations, norms, deflation_limit)?;
        }
    }
    if need_left {
        resize_workspace(basis, rows, T::zero())?;
    }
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
            write_rotations(out, rotations, order, false);
        } else {
            write_left(out, columns, norms, order, basis, false)?;
        }
    }
    if let Some(out) = vh {
        if wide {
            write_left(out, columns, norms, order, basis, true)?;
        } else {
            write_rotations(out, rotations, order, true);
        }
    }
    Ok(())
}

fn read_columns<T: SvdScalar>(
    a: MatrixRef<'_, T>,
    columns: &mut [T],
    rows: usize,
    wide: bool,
) -> Result<(), LapackError> {
    if rows == 0 {
        return Ok(());
    }
    for (j, column) in columns.chunks_exact_mut(rows).enumerate() {
        for (i, entry) in column.iter_mut().enumerate() {
            *entry = if wide { a[(j, i)].conj() } else { a[(i, j)] };
            if entry.svd_component_max().is_none() {
                return Err(LapackError::NonFiniteInput);
            }
        }
    }
    Ok(())
}

const COMPLEX_GRAM_LIMIT: usize = 128;

// For well-conditioned complex jobs reduce AᴴA (AAᴴ for wide inputs)
// to a tridiagonal matrix. The phase of each off-diagonal can be removed by
// a diagonal unitary similarity, so only its magnitude enters the QL step.
fn complex_gram<T: SvdScalar>(
    columns: &[T],
    rows: usize,
    gram: &mut [T],
    norms: &mut [ColumnNorm],
    vectors: &mut [T],
) -> bool {
    let n = norms.len();
    let mut phases = [T::one(); COMPLEX_GRAM_LIMIT];
    let mut taus = [T::Real::zero(); COMPLEX_GRAM_LIMIT];
    let mut diagonal = [0.; COMPLEX_GRAM_LIMIT];
    let mut off = [0.; COMPLEX_GRAM_LIMIT];
    let diagonal = &mut diagonal[..n];
    let off = &mut off[..n];
    let minimum: f64 = T::Real::minimum_normal().into();
    let mut scale = 0_f64;
    for (d, x) in diagonal.iter_mut().zip(columns.chunks_exact(rows)) {
        *d = T::svd_inner(x, x).real().into();
        if !(minimum.sqrt()..=minimum.sqrt().recip()).contains(d) {
            return false;
        }
        scale = scale.max(*d);
    }
    let inverse = T::Real::from_f64(scale.recip());
    for (i, x) in columns.chunks_exact(rows).enumerate() {
        gram[i * n + i] = T::from_real(T::Real::from_f64(diagonal[i] / scale));
        for (j, y) in columns.chunks_exact(rows).enumerate().skip(i + 1) {
            gram[i * n + j] = T::svd_inner(y, x).svd_scale(inverse);
        }
    }

    for k in 0..n {
        diagonal[k] = gram[k * n + k].real().into();
        if k + 1 == n {
            break;
        }
        let (leading, trailing) = gram.split_at_mut((k + 1) * n);
        let v = &mut leading[k * n + k + 1..];
        let norm: f64 = T::svd_inner(v, v).real().into();
        if norm < minimum {
            continue;
        }
        let norm = norm.sqrt();
        off[k] = norm;
        let head: f64 = v[0].svd_abs().into();
        // Do not divide by a subnormal phase magnitude. In this case
        // the first entry is negligible compared with the column norm.
        let phase = if head < minimum {
            T::one()
        } else {
            v[0].svd_divide(T::Real::from_f64(head))
        };
        phases[k + 1] = -phases[k] * phase.conj();
        let factor = phase.svd_scale(T::Real::from_f64(1. / (head + norm)));
        for x in &mut v[1..] {
            *x = x.conj() * factor;
        }
        v[0] = T::one();
        let tau = T::Real::from_f64(1. + head / norm);

        taus[k] = tau;
        // Apply H B H with H = I - tau v vᴴ using only B's upper triangle.
        let mut work = [T::zero(); COMPLEX_GRAM_LIMIT];
        let work = &mut work[..v.len()];
        for (i, row) in trailing.chunks_exact(n).enumerate() {
            let active = &row[k + 1 + i..];
            work[i] = work[i] + crate::matrix::matrix_dot(active, &v[i..]);
            for (dst, &z) in work[i + 1..].iter_mut().zip(&active[1..]) {
                *dst = *dst + z.conj() * v[i];
            }
        }
        let correction = T::Real::from_f64(-0.5) * tau * T::svd_inner(v, work).real();
        for (dst, &x) in work.iter_mut().zip(v.iter()) {
            *dst = (*dst + x.svd_scale(correction)).svd_scale(tau);
        }
        for (i, row) in trailing.chunks_exact_mut(n).enumerate() {
            for ((dst, &x), &y) in row[k + 1 + i..].iter_mut().zip(&v[i..]).zip(&work[i..]) {
                *dst = *dst - (v[i] * y.conj() + work[i] * x.conj());
            }
        }
    }
    if !vectors.is_empty() {
        vectors.fill(T::zero());
        for i in 0..n {
            vectors[i * n + i] = phases[i];
        }
    }
    if !tridiagonal_ql(diagonal, off, |i, c, s| {
        if !vectors.is_empty() {
            let (left, right) = pair(vectors, n, i, i + 1);
            let sine = T::from_real(T::Real::from_f64(s));
            rotate_columns(left, right, T::Real::from_f64(c), sine, sine);
        }
    }) {
        return false;
    }
    // Squaring the spectrum amplifies error for poorly conditioned inputs.
    // Keep Jacobi for those and for all rank-revealing least-squares jobs.
    let largest = diagonal.iter().copied().fold(0., f64::max);
    if diagonal.iter().any(|&d| d <= largest / 16.) {
        return false;
    }
    let root = scale.sqrt();
    for (dst, &d) in norms.iter_mut().zip(diagonal.iter()) {
        *dst = ColumnNorm::new(root * d.sqrt());
    }
    if !vectors.is_empty() {
        for k in (0..n - 1).rev() {
            if taus[k] == T::Real::zero() {
                continue;
            }
            let v = &gram[k * n + k + 1..(k + 1) * n];
            for column in vectors.chunks_exact_mut(n) {
                let active = &mut column[k + 1..];
                let weight = T::svd_inner(active, v).svd_scale(taus[k]);
                for (x, &y) in active.iter_mut().zip(v) {
                    *x = *x - weight * y;
                }
            }
        }
    }
    true
}

const GRAM_LIMIT: usize = 512;

// The squared-spectrum route uses a tight condition bound before returning
// any singular value. Jacobi handles problems with smaller directions.
fn try_gram_values<T: SvdScalar>(
    a: MatrixRef<'_, T>,
    singular: &mut [T::Real],
    columns: &mut Vec<T>,
    storage: &mut Vec<f64>,
) -> Result<bool, LapackError> {
    // Use the smaller of AᵀA and AAᵀ. The caller bounds n by GRAM_LIMIT.
    let (m, n) = (a.rows().max(a.cols()), a.rows().min(a.cols()));
    resize_matrix(columns, m, n)?;
    read_columns(a, columns, m, a.rows() < a.cols())?;
    resize_workspace(storage, n * n + 3 * n, 0.)?;
    let (gram, scratch) = storage.split_at_mut(n * n);
    let (diagonal, scratch) = scratch.split_at_mut(n);
    let (off, work) = scratch.split_at_mut(n);
    off.fill(0.);

    let mut scale: f64 = 0.;
    for (i, x) in columns.chunks_exact(m).enumerate() {
        let diagonal = T::svd_gram_inner(x, x);
        if !f64::is_finite(diagonal) || diagonal == 0. {
            return Ok(false);
        }
        gram[i * n + i] = diagonal;
        scale = scale.max(diagonal);
    }
    if !(f64::MIN_POSITIVE.sqrt()..=f64::MAX.sqrt()).contains(&scale) {
        return Ok(false);
    }
    let inverse = scale.recip();
    for (i, x) in columns.chunks_exact(m).enumerate() {
        gram[i * n + i] *= inverse;
        for (j, y) in columns.chunks_exact(m).enumerate().skip(i + 1) {
            let dot: f64 = T::svd_gram_inner(x, y);
            gram[i * n + j] = dot * inverse;
        }
    }

    gram_tridiagonal(gram, diagonal, off, work);
    if !tridiagonal_ql(diagonal, off, |_, _, _| {}) {
        return Ok(false);
    }
    diagonal.sort_unstable_by(|x, y| y.total_cmp(x));
    // Squaring the spectrum amplifies relative error at the bottom.
    // Accept only condition numbers strictly below eight.
    if !diagonal.iter().all(|v| v.is_finite())
        || diagonal[0] <= 0.
        || diagonal[n - 1] <= diagonal[0] / 64.
    {
        return Ok(false);
    }
    let root = scale.sqrt();
    for (value, &squared) in singular.iter_mut().zip(diagonal.iter()) {
        *value = T::Real::from_f64(squared.sqrt() * root);
    }
    Ok(true)
}

// Reduce the upper triangle by Householder similarities. The vector and
// workspace are restricted to the trailing block at each step.
fn gram_tridiagonal(gram: &mut [f64], diagonal: &mut [f64], off: &mut [f64], work: &mut [f64]) {
    let n = diagonal.len();
    for (k, diagonal) in diagonal.iter_mut().enumerate() {
        let (leading, trailing) = gram.split_at_mut((k + 1) * n);
        *diagonal = leading[k * n + k];
        if k + 1 == n {
            break;
        }
        let v = &mut leading[k * n + k + 1..];
        let (head, tail) = v.split_first_mut().expect("nonempty reflector");
        let tail_squared = crate::simd::dot_f64(tail, tail);
        if tail_squared == 0. {
            off[k] = *head;
            continue;
        }
        let beta = -(*head * *head + tail_squared).sqrt().copysign(*head);
        let tau = 1. - *head / beta;
        let inverse = (*head - beta).recip();
        for value in tail {
            *value *= inverse;
        }
        *head = 1.;
        off[k] = beta;

        let work = &mut work[..v.len()];
        work.fill(0.);
        for (i, row) in trailing.chunks_exact(n).enumerate() {
            let active = &row[k + 1 + i..n];
            work[i] += crate::simd::dot_f64(active, &v[i..]);
            for (entry, &value) in work[i + 1..].iter_mut().zip(&active[1..]) {
                *entry += v[i] * value;
            }
        }
        let correction = -0.5 * tau * crate::simd::dot_f64(v, work);
        for (entry, &value) in work.iter_mut().zip(v.iter()) {
            *entry = tau * (*entry + correction * value);
        }
        for (i, row) in trailing.chunks_exact_mut(n).enumerate() {
            for ((entry, &x), &y) in row[k + 1 + i..n].iter_mut().zip(&v[i..]).zip(&work[i..]) {
                *entry -= v[i] * y + work[i] * x;
            }
        }
    }
}

fn svd_tall_qr<T: SvdScalar>(
    a: MatrixRef<'_, T>,
    singular: &mut [T::Real],
    u: Option<MatrixMut<'_, T>>,
    vh: Option<MatrixMut<'_, T>>,
    magnitudes: &mut [ColumnNorm],
    scratch: &mut JacobiWork<T>,
    gemm: Option<&mut GemmWorkspace>,
) -> Result<(), LapackError> {
    let (m, n) = a.shape();
    let mut factors = buffer(m, n, T::zero())?;
    for (i, row) in factors.chunks_exact_mut(n).enumerate() {
        row.copy_from_slice(a.row(i));
    }
    let mut tau = filled_workspace(n, T::zero())?;
    let qr = MatrixMut::new(&mut factors, m, n).expect("allocated QR factors");
    if let Some(gemm) = gemm {
        T::svd_qr_with_gemm(qr, &mut tau, gemm)?;
    } else {
        T::svd_qr(qr, &mut tau)?;
    }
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
        scratch,
        None,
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
    b: MatrixMut<'_, T>,
    singular: &mut [T::Real],
    rcond: T::Real,
) -> Result<usize, LapackError> {
    gelss_with_workspace(a, b, singular, rcond, &mut SvdWork::default(), None)
}

pub(crate) fn gelss_with_workspace<T: SvdScalar>(
    a: MatrixRef<'_, T>,
    mut b: MatrixMut<'_, T>,
    singular: &mut [T::Real],
    rcond: T::Real,
    scratch: &mut SvdWork<T>,
    mut workspace: Option<&mut GemmWorkspace>,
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
    let LeastSquaresWork {
        u,
        vh,
        b_scaled,
        projected,
        solution,
        magnitudes,
    } = &mut scratch.least_squares;
    resize_matrix(u, m, k)?;
    resize_matrix(vh, k, n)?;
    resize_matrix(b_scaled, m, nrhs)?;
    resize_matrix(projected, k, nrhs)?;
    resize_matrix(solution, n, nrhs)?;
    resize_workspace(magnitudes, k, ColumnNorm::ZERO)?;
    solution.fill(T::zero());
    for (i, row) in b_scaled.chunks_mut(nrhs.max(1)).enumerate() {
        row.copy_from_slice(b.row(i));
    }
    let b_scale = T::Real::from_f64(rhs_scaling_factor::<T>(b_scaled, m)?);
    if b_scale != T::Real::one() {
        for value in b_scaled.iter_mut() {
            *value = value.svd_scale(b_scale);
        }
    }
    svd_with_magnitudes(
        a,
        singular,
        Some(MatrixMut::new(u, m, k).expect("allocated U")),
        Some(MatrixMut::new(vh, k, n).expect("allocated V adjoint")),
        magnitudes,
        // A zero cutoff keeps the direct method's handling of exact
        // dependencies instead of counting roundoff from the QR reduction.
        rcond != T::Real::zero(),
        &mut scratch.jacobi,
        workspace.as_deref_mut(),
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
        adjoint_multiply(
            workspace.as_deref_mut(),
            MatrixRef::new(u, m, k)
                .expect("allocated U")
                .submatrix(0..m, 0..rank),
            MatrixRef::new(b_scaled, m, nrhs).expect("allocated RHS"),
            MatrixMut::new(projected, rank, nrhs).expect("allocated projection"),
        );

        let rhs_scale = ColumnNorm::new(b_scale.into());
        for (i, row) in projected[..rank * nrhs].chunks_exact_mut(nrhs).enumerate() {
            magnitudes[i].multiply(rhs_scale).divide_row(row);
        }
        adjoint_multiply(
            workspace,
            MatrixRef::new(vh, rank, n).expect("allocated right singular vectors"),
            MatrixRef::new(projected, rank, nrhs).expect("allocated projection"),
            MatrixMut::new(solution, n, nrhs).expect("allocated solution"),
        );
    }
    for i in 0..n {
        b.row_mut(i)
            .copy_from_slice(&solution[i * nrhs..(i + 1) * nrhs]);
    }
    Ok(rank)
}

fn adjoint_multiply<T: MatrixScalar>(
    workspace: Option<&mut GemmWorkspace>,
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    out: MatrixMut<'_, T>,
) {
    if let Some(workspace) = workspace {
        let backend = workspace
            .mul_mat_into_with(
                a,
                b,
                out,
                GemmOptions {
                    op_a: Transpose::ConjugateTranspose,
                    ..GemmOptions::default()
                },
            )
            .expect("least-squares product dimensions agree");
        super::report_gemm_backend(backend);
    } else {
        gemm(
            T::one(),
            a,
            Transpose::ConjugateTranspose,
            b,
            Transpose::None,
            T::zero(),
            out,
        )
        .expect("least-squares product dimensions agree");
    }
}

fn resize_matrix<T: MatrixScalar>(
    buffer: &mut Vec<T>,
    m: usize,
    n: usize,
) -> Result<(), LapackError> {
    resize_workspace(
        buffer,
        m.checked_mul(n).ok_or(LapackError::WorkspaceAllocation)?,
        T::zero(),
    )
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

// Classical one-sided Jacobi applies a single plane rotation to the
// unnormalized columns. Use it for well-scaled real values-only problems.
// The scale-aware path retains small or dependent singular directions.
fn diagonalize_values<T: SvdScalar>(
    columns: &mut [T],
    rows: usize,
    norms: &mut [ColumnNorm],
) -> bool {
    let k = norms.len();
    let mut squared = [0.; 64];
    let squared = &mut squared[..k];
    for (length, column) in squared.iter_mut().zip(columns.chunks_exact(rows)) {
        *length = T::svd_inner(column, column).real().into();
        if !length.is_finite() || (*length == 0. && column.iter().any(|&value| value != T::zero()))
        {
            return false;
        }
    }
    let epsilon: f64 = T::Real::epsilon().into();
    let minimum_normal: f64 = T::Real::minimum_normal().into();
    let largest = squared.iter().copied().fold(0., f64::max);
    let floor = ((64. * epsilon).powi(2) * largest).max(minimum_normal.sqrt());
    let ceiling = minimum_normal.sqrt().recip();
    if largest > ceiling || squared.iter().any(|&length| length != 0. && length < floor) {
        return false;
    }
    for _ in 0..(32 + 4 * k.ilog2()) {
        let mut changed = false;
        for q in 1..k {
            for p in 0..q {
                let (np, nq) = (squared[p], squared[q]);
                if np == 0. || nq == 0. {
                    continue;
                }
                let (left, right) = pair(columns, rows, p, q);
                let dot: f64 = T::svd_inner(left, right).real().into();
                if dot.abs() <= 8. * epsilon * (np * nq).sqrt() {
                    continue;
                }
                let gap = nq - np;
                let coupling = 2. * dot;
                let t = coupling * 1_f64.copysign(gap) / (gap.abs() + finite_hypot(gap, coupling));
                let cosine = 1. / (1. + t * t).sqrt();
                let sine = T::from_real(T::Real::from_f64(cosine * t));
                rotate_columns(left, right, T::Real::from_f64(cosine), sine, sine);
                squared[p] = T::svd_inner(left, left).real().into();
                squared[q] = T::svd_inner(right, right).real().into();
                if !(floor..=ceiling).contains(&squared[p])
                    || !(floor..=ceiling).contains(&squared[q])
                {
                    return false;
                }
                changed = true;
            }
        }
        if !changed {
            for (norm, &length) in norms.iter_mut().zip(squared.iter()) {
                *norm = ColumnNorm::new(length.sqrt());
            }
            return true;
        }
    }
    false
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
                let correlation = T::svd_inner(right, left);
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
                let denom = gap.abs() + finite_hypot(gap, coupling);
                let t = (coupling / denom).copysign(gap);
                let cosine = (1. + t * t).sqrt().recip();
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

#[cfg(test)]
mod gram_tests {
    use super::{gesvd, try_gram_values, MatrixRef};

    #[test]
    fn fp32_gram_widens_before_multiplication_and_rejects_small_directions() {
        const N: usize = 17;
        let mut columns = Vec::new();
        let mut gram = Vec::new();
        for (m, n) in [(N, 2 * N), (2 * N, N)] {
            let stride = n + 3;
            let mut data = vec![f32::NAN; m * stride];
            let mut values = [-1.0; N];
            for scale in [2_f32.powi(100), 2_f32.powi(-100), 1.0] {
                for (i, row) in data.chunks_exact_mut(stride).enumerate() {
                    row[..n].fill(0.);
                    if i < N {
                        row[i] = scale * (2. - i as f32 / N as f32);
                    }
                }
                // Rotate a pair in the larger dimension, leaving the
                // singular values unchanged and testing off-diagonal terms.
                let a = data[0];
                let b = data[stride + 1];
                data[0] = 0.8 * a;
                data[stride + 1] = 0.8 * b;
                data[1] = 0.6 * a;
                data[stride] = -0.6 * b;
                let view = MatrixRef::with_stride(&data, m, n, stride).unwrap();
                assert!(try_gram_values(view, &mut values, &mut columns, &mut gram).unwrap());
                gesvd(view, &mut values, None, None).unwrap();
                for (i, value) in values.iter().enumerate() {
                    assert!(
                        (value / scale - (2. - i as f32 / N as f32)).abs() <= 2. * f32::EPSILON
                    );
                }
            }
            data[(N - 1) * (stride + 1)] = 1e-12;
            let view = MatrixRef::with_stride(&data, m, n, stride).unwrap();
            values.fill(-1.);
            assert!(!try_gram_values(view, &mut values, &mut columns, &mut gram).unwrap());
            assert_eq!(values, [-1.; N]);
            gesvd(view, &mut values, None, None).unwrap();
            assert!((values[N - 1] / 1e-12 - 1.).abs() < 1e-5);
            data[1] = f32::INFINITY;
            let view = MatrixRef::with_stride(&data, m, n, stride).unwrap();
            assert_eq!(
                gesvd(view, &mut values, None, None),
                Err(super::LapackError::NonFiniteInput)
            );
        }
    }

    #[test]
    fn guarded_values_path_keeps_clustered_scales_and_rank() {
        const N: usize = 16;
        const ROWS: usize = N * 2;
        const STRIDE: usize = N + 3;
        let cutoff = 0.5;
        let step = 2_f64.powi(-12);
        for (smallest, scale, accepted) in [
            (cutoff + step, 1., true),
            (cutoff - step, 1., false),
            (0., 1., false),
            (1., 2_f64.powi(-600), false),
            (1., 2_f64.powi(600), false),
        ] {
            let mut expected = [2.; N];
            expected[0] = 4.;
            expected[1] += 2_f64.powi(-30);
            expected[N - 1] = smallest;
            let mut a = [f64::NAN; ROWS * STRIDE];
            for (i, row) in a.chunks_exact_mut(STRIDE).enumerate() {
                for (j, entry) in row[..N].iter_mut().enumerate() {
                    // The normalized Hadamard similarity preserves the
                    // known singular values and keeps the matrix dense.
                    *entry = if i < N {
                        let dot = expected
                            .iter()
                            .enumerate()
                            .map(|(k, &value)| {
                                if (((i ^ j) & k).count_ones() & 1) == 0 {
                                    value
                                } else {
                                    -value
                                }
                            })
                            .sum::<f64>();
                        (scale / N as f64) * dot
                    } else {
                        0.
                    };
                }
            }
            let a = MatrixRef::with_stride(&a, ROWS, N, STRIDE).unwrap();
            let mut values = [-1.; N];
            assert_eq!(
                try_gram_values(a, &mut values, &mut Vec::new(), &mut Vec::new()).unwrap(),
                accepted,
                "smallest={smallest:e}, scale={scale:e}",
            );
            if !accepted {
                assert_eq!(values, [-1.; N]);
                gesvd(a, &mut values, None, None).unwrap();
            }
            for (&want, actual) in expected.iter().zip(values) {
                assert!(
                    (actual / scale - want).abs() < 2e-13,
                    "expected {want:e}, got {:e} after undoing scale",
                    actual / scale,
                );
            }
        }
    }

    #[test]
    fn guarded_wide_values_reuse_storage_and_reject_small_directions() {
        let mut columns = Vec::new();
        let mut gram = Vec::new();
        for n in [super::GRAM_LIMIT, 49] {
            let stride = 2 * n + 3;
            let mut data = vec![f64::NAN; n * stride];
            let mut values = vec![-1.; n];
            // Rotate pairs of orthogonal rows. The singular values stay
            // known while the Gram matrix has nonzero off-diagonals.
            let sigma = |i: usize| 2. - i as f64 / n as f64;
            for (i, row) in data.chunks_exact_mut(stride).enumerate() {
                row[..2 * n].fill(0.);
                let j = i ^ 1;
                if j < n {
                    row[i] = 0.8 * sigma(i);
                    row[j] = if i < j { 0.6 } else { -0.6 } * sigma(j);
                } else {
                    row[i] = sigma(i);
                }
            }
            let a = MatrixRef::with_stride(&data, n, 2 * n, stride).unwrap();
            assert!(try_gram_values(a, &mut values, &mut columns, &mut gram).unwrap());
            for (i, &v) in values.iter().enumerate() {
                assert!((v - sigma(i)).abs() < 2e-13);
            }
            data[..2 * n].fill(0.);
            data[n] = 1e-14;
            let a = MatrixRef::with_stride(&data, n, 2 * n, stride).unwrap();
            assert!(!try_gram_values(a, &mut values, &mut columns, &mut gram).unwrap());
            gesvd(a, &mut values, None, None).unwrap();
            assert!((values[n - 1] / 1e-14 - 1.).abs() < 2e-13);
        }
    }

    #[test]
    fn values_only_preserves_a_tiny_nonzero_direction_after_gram_fallback() {
        const N: usize = 16;
        let mut a = [0.; 2 * N * N];
        for i in 0..N {
            a[i * N + i] = 1.;
        }
        a[1] = 1.;
        a[N + 1] = 1e-12;
        let a = MatrixRef::new(&a, 2 * N, N).unwrap();
        let mut values = [-1.; N];
        assert!(!try_gram_values(a, &mut values, &mut Vec::new(), &mut Vec::new()).unwrap());
        assert_eq!(values, [-1.; N]);
        gesvd(a, &mut values, None, None).unwrap();
        assert!((values[N - 1] / (1e-12 / 2_f64.sqrt()) - 1.).abs() < 2e-13);
    }

    #[test]
    fn complex_gram_reconstructs_padded_tall_and_wide_inputs() {
        use super::{complex_gram, read_columns, ColumnNorm, Complex64, MatrixMut};
        for (m, n) in [(37, 19), (19, 37), (16, 16)] {
            let k = m.min(n);
            let rows = m.max(n);
            let mut a = vec![Complex64::new(f64::NAN, f64::NAN); m * (n + 3)];
            for (i, row) in a.chunks_exact_mut(n + 3).enumerate() {
                for (j, z) in row[..n].iter_mut().enumerate() {
                    let p = (i * n + j) as f64;
                    *z = Complex64::new(
                        if i == j { 3. } else { 0. } + p.sin() * 0.03,
                        (p * p).cos() * 0.04,
                    );
                }
            }
            let a = MatrixRef::with_stride(&a, m, n, n + 3).unwrap();
            let mut columns = vec![Complex64::default(); rows * k];
            read_columns(a, &mut columns, rows, n > m).unwrap();
            assert!(complex_gram(
                &columns,
                rows,
                &mut vec![Complex64::default(); k * k],
                &mut vec![ColumnNorm::ZERO; k],
                &mut []
            ));
            let mut s = vec![0.; k];
            let mut values = vec![0.; k];
            gesvd(a, &mut values, None, None).unwrap();
            let mut u = vec![Complex64::default(); m * m];
            let mut vh = vec![Complex64::default(); n * n];
            gesvd(
                a,
                &mut s,
                Some(MatrixMut::new(&mut u, m, m).unwrap()),
                Some(MatrixMut::new(&mut vh, n, n).unwrap()),
            )
            .unwrap();
            assert_eq!(s, values);
            for i in 0..m {
                for j in 0..n {
                    let z = (0..k).fold(Complex64::default(), |sum, p| {
                        sum + u[i * m + p] * Complex64::new(s[p], 0.) * vh[p * n + j]
                    });
                    let err = z - a[(i, j)];
                    assert!(err.re.hypot(err.im) < 1e-12, "reconstruction {i} {j} {err}");
                }
            }
            for (q, len) in [(&u, m), (&vh, n)] {
                for i in 0..len {
                    for j in 0..len {
                        let dot = (0..len).fold(Complex64::default(), |sum, p| {
                            sum + q[i * len + p].conj() * q[j * len + p]
                        });
                        let err = dot - Complex64::new(if i == j { 1. } else { 0. }, 0.);
                        assert!(err.re.hypot(err.im) < 1e-11, "orthogonality {i} {j} {err}");
                    }
                }
            }
        }
    }

    #[test]
    fn single_complex_gram_preserves_a_known_spectrum() {
        use super::{Complex32, MatrixMut};
        const N: usize = 32;
        // A unitary Fourier matrix with independently scaled rows.
        let mut a = [Complex32::default(); N * N];
        for i in 0..N {
            let scale = (1. + i as f64 / N as f64) / (N as f64).sqrt();
            for j in 0..N {
                let (s, c) = (std::f64::consts::TAU * (i * j) as f64 / N as f64).sin_cos();
                a[i * N + j] = Complex32::new((c * scale) as f32, (s * scale) as f32);
            }
        }
        let mut values = [0.; N];
        let mut right = [Complex32::default(); N * N];
        gesvd(
            MatrixRef::new(&a, N, N).unwrap(),
            &mut values,
            None,
            Some(MatrixMut::new(&mut right, N, N).unwrap()),
        )
        .unwrap();
        for (i, &s) in values.iter().enumerate() {
            let expected = 1. + (N - 1 - i) as f32 / N as f32;
            assert!((s - expected).abs() < 2e-5);
            // Each right singular vector is a scaled Fourier row, up to phase.
            let dot = (0..N).fold(Complex32::default(), |sum, j| {
                sum + a[(N - 1 - i) * N + j].conj() * right[i * N + j]
            });
            assert!((dot.re.hypot(dot.im) - expected).abs() < 2e-5);
        }
    }

    #[test]
    fn complex_gram_handles_a_subnormal_reflector_head() {
        use super::{Complex64, MatrixMut};
        const N: usize = 16;
        let mut a = [Complex64::default(); N * N];
        for i in 0..N {
            a[i * N + i].re = 1.;
        }
        let tiny = f64::from_bits(1);
        a[1] = Complex64::new(tiny, tiny);
        a[2].re = 0.3;
        let mut values = [0.; N];
        let mut right = [Complex64::default(); N * N];
        gesvd(
            MatrixRef::new(&a, N, N).unwrap(),
            &mut values,
            None,
            Some(MatrixMut::new(&mut right, N, N).unwrap()),
        )
        .unwrap();
        // The nontrivial singular values are those of a 2-by-2 shear.
        let root = 1_f64.hypot(0.15);
        assert!((values[0] - (root + 0.15)).abs() < 1e-13);
        assert!((values[N - 1] - (root - 0.15)).abs() < 1e-13);
        for row in right.chunks_exact(N) {
            let norm = row.iter().map(|z| z.re * z.re + z.im * z.im).sum::<f64>();
            assert!((norm - 1.).abs() < 1e-13);
        }
    }

    #[test]
    fn complex_gram_falls_back_for_nearly_dependent_columns() {
        use super::{Complex64, MatrixMut};
        const N: usize = 16;
        let mut a = [Complex64::default(); N * N];
        for i in 0..N {
            a[i * N + i].re = 1.;
        }
        a[1].im = 1.;
        a[N + 1].re = 1e-12;
        let mut values = [0.; N];
        let mut left = [Complex64::default(); N * N];
        gesvd(
            MatrixRef::new(&a, N, N).unwrap(),
            &mut values,
            Some(MatrixMut::new(&mut left, N, N).unwrap()),
            None,
        )
        .unwrap();
        assert!((values[N - 1] / (1e-12 / 2_f64.sqrt()) - 1.).abs() < 1e-12);
    }
}
