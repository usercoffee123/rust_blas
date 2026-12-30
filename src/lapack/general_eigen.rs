//! Complex Schur forms and nonsymmetric eigensystems.

use super::{
    complex_qr, filled_workspace, getrs, qr_views::subview, symmetric_eigen::finite_hypot,
    LapackError, LapackScalar,
};
use crate::{Complex32, Complex64, MatrixMut, MatrixRef, Side, Transpose, Vector};

mod pencil;
use pencil::{pencil, reveal_infinite, Shift};

type C = Complex64;
const ZERO: C = C::new(0.0, 0.0);
const ONE: C = C::new(1.0, 0.0);

/// Input precision for the nonsymmetric eigenvalue routines.
pub trait GeneralEigenScalar: LapackScalar {
    /// The corresponding complex precision.
    type Complex: LapackScalar;

    #[doc(hidden)]
    const MAX_EIGEN_COMPONENT: f64;

    #[doc(hidden)]
    fn to_eigen_work(self) -> Complex64;

    #[doc(hidden)]
    fn from_eigen_work(value: Complex64) -> Self::Complex;
}

macro_rules! scalar {
    ($input:ty, $output:ty, $limit:expr, $to:expr, $from:expr) => {
        impl GeneralEigenScalar for $input {
            type Complex = $output;

            const MAX_EIGEN_COMPONENT: f64 = $limit;

            fn to_eigen_work(self) -> Complex64 {
                ($to)(self)
            }

            fn from_eigen_work(value: Complex64) -> Self::Complex {
                ($from)(value)
            }
        }
    };
}

scalar!(
    f32,
    Complex32,
    f32::MAX as f64,
    |x| C::new(f64::from(x), 0.),
    |z: C| Complex32::new(z.re as f32, z.im as f32)
);
scalar!(f64, C, f64::MAX, |x| C::new(x, 0.), |z| z);
scalar!(
    Complex32,
    Complex32,
    f32::MAX as f64,
    |x: Complex32| C::new(f64::from(x.re), f64::from(x.im)),
    |z: C| Complex32::new(z.re as f32, z.im as f32)
);
scalar!(C, C, f64::MAX, |z| z, |z| z);

/// Which eigenvectors to return.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeneralEigenvectors {
    /// Return only eigenvalues.
    ValuesOnly,
    /// Return left eigenvectors.
    Left,
    /// Return right eigenvectors.
    Right,
    /// Return both sets of eigenvectors.
    Both,
}

/// A complex Schur decomposition A = Z T Zᴴ.
#[derive(Clone, Debug)]
pub struct Schur<C> {
    /// Matrix order.
    pub n: usize,
    /// Row-major upper triangular Schur form T.
    pub form: Vec<C>,
    /// Row-major unitary Schur vectors Z.
    pub vectors: Vec<C>,
    /// Diagonal of T in Schur order.
    pub values: Vec<C>,
}

/// Eigenvalues and optional eigenvectors of a general matrix.
#[derive(Clone, Debug)]
pub struct GeneralEigen<C> {
    /// Matrix order.
    pub n: usize,
    /// Eigenvalues in Schur order.
    pub values: Vec<C>,
    /// Row-major matrix whose columns are normalized left eigenvectors.
    pub left: Option<Vec<C>>,
    /// Row-major matrix whose columns are normalized right eigenvectors.
    pub right: Option<Vec<C>>,
}

/// A complex generalized Schur decomposition of a regular pencil.
#[derive(Clone, Debug)]
pub struct GeneralizedSchur<C> {
    /// Matrix order.
    pub n: usize,
    /// Row-major upper triangular S, where A = Q S Zᴴ.
    pub a: Vec<C>,
    /// Row-major upper triangular T, where B = Q T Zᴴ.
    pub b: Vec<C>,
    /// Row-major left Schur vectors Q.
    pub left: Vec<C>,
    /// Row-major right Schur vectors Z.
    pub right: Vec<C>,
    /// Diagonal of S.
    pub alpha: Vec<C>,
    /// Diagonal of T.
    pub beta: Vec<C>,
}

/// Generalized eigenvalues and optional eigenvectors of A − λ B.
#[derive(Clone, Debug)]
pub struct GeneralizedEigen<C> {
    /// Matrix order.
    pub n: usize,
    /// Homogeneous eigenvalue numerators.
    pub alpha: Vec<C>,
    /// Homogeneous eigenvalue denominators. A zero denominator represents
    /// an infinite eigenvalue.
    pub beta: Vec<C>,
    /// Row-major matrix whose columns are normalized left eigenvectors.
    pub left: Option<Vec<C>>,
    /// Row-major matrix whose columns are normalized right eigenvectors.
    pub right: Option<Vec<C>>,
}

/// Computes a complex Schur form and its unitary basis.
///
/// Real inputs also produce a complex triangular form. The routine
/// reduces to Hessenberg form and uses shifted implicit QR iteration.
/// It reports nonconvergence if an active block cannot be deflated.
pub fn gees<T: GeneralEigenScalar>(a: MatrixRef<'_, T>) -> Result<Schur<T::Complex>, LapackError> {
    let n = a.rows();
    let (a, scale) = prepare(a, false)?;
    let (form, vectors) = schur(a, n, true)?;
    let values = diagonal(&form, n)?;
    Ok(Schur {
        n,
        form: convert::<T>(form, scale)?,
        vectors: convert::<T>(vectors, 1.)?,
        values: convert::<T>(values, scale)?,
    })
}

/// Computes complex eigenvalues and optionally left and right eigenvectors.
///
/// Left vectors satisfy Aᴴ u = conj(λ) u, and right vectors satisfy
/// A v = λ v. Repeated or defective eigenvalues can have dependent
/// eigenvectors. Results are returned in Schur order.
pub fn geev<T: GeneralEigenScalar>(
    a: MatrixRef<'_, T>,
    job: GeneralEigenvectors,
) -> Result<GeneralEigen<T::Complex>, LapackError> {
    let n = a.rows();
    let (a, scale) = prepare(a, false)?;
    let (form, vectors) = schur(a, n, job != GeneralEigenvectors::ValuesOnly)?;
    let (left, right) = eigenvectors(&form, &vectors, n, job)?;
    Ok(GeneralEigen {
        n,
        values: convert::<T>(diagonal(&form, n)?, scale)?,
        left: convert_optional::<T>(left)?,
        right: convert_optional::<T>(right)?,
    })
}

/// Computes a complex generalized Schur form for a regular matrix pencil.
///
/// The reduction uses an invertible member of the pencil. It handles a
/// singular B when such a member can be found and solved accurately.
/// This routine reports an error for a singular pencil or when it
/// cannot form a sufficiently well-conditioned reduction.
pub fn gges<T: GeneralEigenScalar>(
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
) -> Result<GeneralizedSchur<T::Complex>, LapackError> {
    let n = a.rows();
    let pencil = pencil(a, b)?;
    let (form, right) = schur(pencil.reduced, n, true)?;
    let mut left = product(&pencil.member, &right, n)?;
    let mut tau = filled_workspace(n, ZERO)?;
    complex_qr::geqrf(write(&mut left, n), &mut tau)?;
    let mut triangular = filled_workspace(square_len(n)?, ZERO)?;
    for i in 0..n {
        triangular[i * n + i..(i + 1) * n].copy_from_slice(&left[i * n + i..(i + 1) * n]);
    }
    complex_qr::ungqr(write(&mut left, n), &tau)?;
    let transformed = product(&triangular, &form, n)?;
    let (a, mut b) = match pencil.shift {
        Shift::B => (transformed, triangular),
        Shift::A(gamma) => {
            for (r, &t) in triangular.iter_mut().zip(&transformed) {
                *r = *r - gamma * t;
            }
            (triangular, transformed)
        }
    };
    let alpha = diagonal(&a, n)?;
    let mut beta = diagonal(&b, n)?;
    reveal_infinite(&mut beta, pencil.nullity_b);
    for (i, &value) in beta.iter().enumerate() {
        b[i * n + i] = value;
    }
    Ok(GeneralizedSchur {
        n,
        a: convert::<T>(a, pencil.scale_a)?,
        b: convert::<T>(b, pencil.scale_b)?,
        left: convert::<T>(left, 1.)?,
        right: convert::<T>(right, 1.)?,
        alpha: convert::<T>(alpha, pencil.scale_a)?,
        beta: convert::<T>(beta, pencil.scale_b)?,
    })
}

/// Computes homogeneous eigenvalues and optional eigenvectors of a regular pencil.
///
/// An eigenpair satisfies β A v = α B v. The returned left vectors
/// satisfy the adjoint equation with conjugated α and β. Each pair can
/// be scaled by a nonzero common factor without changing the eigenvalue.
/// See the generalized Schur routine for the scope of the reduction.
pub fn ggev<T: GeneralEigenScalar>(
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    job: GeneralEigenvectors,
) -> Result<GeneralizedEigen<T::Complex>, LapackError> {
    let n = a.rows();
    let pencil = pencil(a, b)?;
    let (form, vectors) = schur(pencil.reduced, n, job != GeneralEigenvectors::ValuesOnly)?;
    let (mut left, right) = eigenvectors(&form, &vectors, n, job)?;
    if let Some(left) = left.as_mut() {
        // Left vectors of F⁻¹W become left vectors of the pencil after F⁻ᴴ.
        getrs(
            Transpose::ConjugateTranspose,
            read(&pencil.lu, n),
            &pencil.pivots,
            write(left, n),
        )?;
        normalize_columns(left, n)?;
    }
    let mut alpha = diagonal(&form, n)?;
    let mut beta = filled_workspace(n, ONE)?;
    if let Shift::A(gamma) = pencil.shift {
        for (num, den) in alpha.iter_mut().zip(&mut beta) {
            *den = *num;
            *num = ONE - gamma * *den;
        }
        reveal_infinite(&mut beta, pencil.nullity_b);
    }

    let limit = T::MAX_EIGEN_COMPONENT;
    for (num, den) in alpha.iter_mut().zip(&mut beta) {
        // Rescale each pair only as needed to avoid overflow. Normalizing by the
        // larger matrix scale could underflow a representable nonzero denominator.
        let num_component = component(*num);
        let den_component = component(*den);
        let output_component = (num_component * pencil.scale_a).max(den_component * pencil.scale_b);
        let common = if output_component > limit {
            ((0.5 * limit / pencil.scale_a) / num_component)
                .min((0.5 * limit / pencil.scale_b) / den_component)
        } else {
            1.
        };
        *num = scale_real(scale_real(*num, common), pencil.scale_a);
        *den = scale_real(scale_real(*den, common), pencil.scale_b);
    }
    Ok(GeneralizedEigen {
        n,
        alpha: convert::<T>(alpha, 1.)?,
        beta: convert::<T>(beta, 1.)?,
        left: convert_optional::<T>(left)?,
        right: convert_optional::<T>(right)?,
    })
}

fn square_len(n: usize) -> Result<usize, LapackError> {
    n.checked_mul(n).ok_or(LapackError::WorkspaceAllocation)
}

fn prepare<T: GeneralEigenScalar>(
    a: MatrixRef<'_, T>,
    pencil: bool,
) -> Result<(Vec<C>, f64), LapackError> {
    let n = a.rows();
    if a.cols() != n {
        return Err(LapackError::ShapeMismatch);
    }
    let mut result = filled_workspace(square_len(n)?, ZERO)?;
    for i in 0..n {
        for (j, &value) in a.row(i).iter().enumerate() {
            let value = value.to_eigen_work();
            if !value.re.is_finite() || !value.im.is_finite() {
                return Err(LapackError::NonFiniteInput);
            }
            result[i * n + j] = value;
        }
    }
    let max = max_component(&result);
    let scale = if max > 0. && (pencil || !(1e-100..=1e100).contains(&max)) {
        max
    } else {
        1.
    };
    if scale != 1. {
        for value in &mut result {
            *value = divide_real(*value, scale);
        }
    }
    Ok((result, scale))
}

fn convert<T: GeneralEigenScalar>(
    work: Vec<C>,
    scale: f64,
) -> Result<Vec<T::Complex>, LapackError> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(work.len())
        .map_err(|_| LapackError::WorkspaceAllocation)?;
    output.extend(
        work.into_iter()
            .map(|value| T::from_eigen_work(scale_real(value, scale))),
    );
    Ok(output)
}

fn convert_optional<T: GeneralEigenScalar>(
    work: Option<Vec<C>>,
) -> Result<Option<Vec<T::Complex>>, LapackError> {
    work.map(|values| convert::<T>(values, 1.)).transpose()
}

fn read(a: &[C], n: usize) -> MatrixRef<'_, C> {
    MatrixRef::new(a, n, n).expect("allocated square matrix")
}

fn write(a: &mut [C], n: usize) -> MatrixMut<'_, C> {
    MatrixMut::new(a, n, n).expect("allocated square matrix")
}

fn product(a: &[C], b: &[C], n: usize) -> Result<Vec<C>, LapackError> {
    let mut c = filled_workspace(square_len(n)?, ZERO)?;
    let mut workspace = super::default_gemm_workspace();
    let mut blocks = super::BlockGemm::new(Some(&mut workspace));
    blocks.multiply(
        ONE,
        read(a, n),
        read(b, n),
        Transpose::None,
        ZERO,
        write(&mut c, n),
    );
    super::report_block_backend(&blocks);
    Ok(c)
}

fn diagonal(a: &[C], n: usize) -> Result<Vec<C>, LapackError> {
    let mut values = filled_workspace(n, ZERO)?;
    for (i, value) in values.iter_mut().enumerate() {
        *value = a[i * n + i];
    }
    Ok(values)
}

fn magnitude(value: C) -> f64 {
    finite_hypot(value.re, value.im)
}

fn component(value: C) -> f64 {
    value.re.abs().max(value.im.abs())
}

fn max_component(values: &[C]) -> f64 {
    values.iter().fold(0., |max, &v| max.max(component(v)))
}

fn scale_real(value: C, scale: f64) -> C {
    C::new(value.re * scale, value.im * scale)
}

fn divide_real(value: C, divisor: f64) -> C {
    C::new(value.re / divisor, value.im / divisor)
}

fn rotation(a: C, b: C) -> (f64, C) {
    if b == ZERO {
        return (1., ZERO);
    }
    let scale = component(a).max(component(b));
    let (a, b) = (divide_real(a, scale), divide_real(b, scale));
    let abs_a = magnitude(a);
    let length = finite_hypot(abs_a, magnitude(b));
    let phase = if abs_a == 0. {
        ONE
    } else {
        divide_real(a, abs_a)
    };
    (abs_a / length, phase * divide_real(b.conj(), length))
}

#[inline]
fn rotate_complex64(c: f64, s: C, x: &mut [C], y: &mut [C]) {
    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    if x.len() >= 16 {
        #[cfg(feature = "openblas-bench")]
        if super::benchmark::force_portable() {
            return super::symmetric_eigen::rotate_complex64(c, s, x, y);
        }
        if let Some(cpu) = crate::backend::x86::detect() {
            super::report_gemm_backend(crate::GemmBackend::Custom(cpu.name()));
            return blas_rust_x86::eigen::rotate(
                cpu,
                c,
                [s.re, s.im],
                bytemuck::cast_slice_mut(x),
                bytemuck::cast_slice_mut(y),
            );
        }
    }
    super::symmetric_eigen::rotate_complex64(c, s, x, y);
}

fn left_rotate(a: &mut [C], n: usize, p: usize, first_col: usize, end: usize, c: f64, s: C) {
    let (head, tail) = a.split_at_mut((p + 1) * n);
    let upper = &mut head[p * n + first_col..p * n + end];
    let lower = &mut tail[first_col..end];
    rotate_complex64(c, -s.conj(), upper, lower);
}

#[inline]
fn rotate_pair(row: &mut [C], p: usize, c: f64, s: C) {
    let (x, y) = (row[p], row[p + 1]);
    row[p] = scale_real(x, c) + y * s.conj();
    row[p + 1] = scale_real(y, c) - x * s;
}

// Each row depends on its preceding rotation. Process four independent
// rows together to overlap those chains while reusing the rotation data.
fn finish_rotations(a: &mut [C], n: usize, first: usize, low: usize, rotations: &[(f64, C)]) {
    let bottom = rotations.len();
    let mut r = first;
    while bottom - r >= 4 {
        let start = (r + 4).max(low);
        let (a0, rest) = a[r * n..(r + 4) * n].split_at_mut(n);
        let (a1, rest) = rest.split_at_mut(n);
        let (a2, a3) = rest.split_at_mut(n);
        let mut rows = [a0, a1, a2, a3];
        for (i, row) in rows.iter_mut().enumerate() {
            let from = (r + i + 1).max(low);
            for (p, &(c, s)) in (from..).zip(&rotations[from..start]) {
                rotate_pair(row, p, c, s);
            }
        }
        let mut carry = std::array::from_fn::<_, 4, _>(|i| rows[i][start]);
        for (p, &(c, s)) in (start..).zip(&rotations[start..]) {
            for (row, x) in rows.iter_mut().zip(&mut carry) {
                let y = row[p + 1];
                row[p] = scale_real(*x, c) + y * s.conj();
                *x = scale_real(y, c) - *x * s;
            }
        }
        for (row, x) in rows.into_iter().zip(carry) {
            row[bottom] = x;
        }
        r += 4;
    }
    for i in r..bottom {
        let start = (i + 1).max(low);
        for (p, &(c, s)) in (start..).zip(&rotations[start..]) {
            rotate_pair(&mut a[i * n..(i + 1) * n], p, c, s);
        }
    }
}

fn rotate_basis_columns(basis_t: &mut [C], n: usize, p: usize, c: f64, s: C) {
    let (head, tail) = basis_t.split_at_mut((p + 1) * n);
    rotate_complex64(c, -s, &mut head[p * n..], &mut tail[..n]);
}

fn reduce_to_hessenberg(
    mut a: MatrixMut<'_, C>,
    mut basis_t: Option<MatrixMut<'_, C>>,
) -> Result<(), LapackError> {
    let n = a.rows();
    if n <= 2 {
        return Ok(());
    }
    // Save the Householder tails in the future basis itself. Forming Q in
    // reverse uses only the shrinking trailing square for each reflector.
    let mut taus = filled_workspace(if basis_t.is_some() { n - 2 } else { 0 }, ZERO)?;
    let mut reflector = filled_workspace(n - 1, ZERO)?;
    let mut work = filled_workspace(n, ZERO)?;
    for j in 0..n - 2 {
        let first = j + 1;
        let len = n - first;
        let v = &mut reflector[..len];
        for (i, value) in v.iter_mut().enumerate() {
            *value = a[(first + i, j)];
        }
        if v[1..].iter().all(|&value| value == ZERO) {
            continue;
        }
        let (beta, tau) = complex_qr::reflector(v);
        a[(first, j)] = beta;
        for i in first + 1..n {
            a[(i, j)] = ZERO;
        }
        // A ← Hᴴ A H with H = I − tau v vᴴ.
        complex_qr::apply_one(
            Side::Left,
            v,
            tau.conj(),
            subview(&mut a, first, first, len, len),
            &mut work,
        );
        complex_qr::apply_one(
            Side::Right,
            v,
            tau,
            subview(&mut a, 0, first, n, len),
            &mut work,
        );
        if let Some(basis_t) = basis_t.as_mut() {
            taus[j] = tau;
            for (i, &value) in v.iter().enumerate().skip(1) {
                basis_t[(first + i, first)] = value;
            }
        }
    }
    if let Some(mut basis) = basis_t {
        // Every reflector leaves the first coordinate alone. The trailing
        // basis is Q = H₁ … Hₙ₋₂. Store its transpose for the QR sweeps.
        complex_qr::ungqr(subview(&mut basis, 1, 1, n - 1, n - 1), &taus)?;
        for i in 1..n {
            for j in 1..i {
                let lower = basis[(i, j)];
                basis[(i, j)] = basis[(j, i)];
                basis[(j, i)] = lower;
            }
        }
    }
    Ok(())
}

fn schur(mut a: Vec<C>, n: usize, want_vectors: bool) -> Result<(Vec<C>, Vec<C>), LapackError> {
    // Store Zᵀ so the two columns touched by each right rotation are contiguous.
    let mut basis_t = if want_vectors {
        filled_workspace(square_len(n)?, ZERO)?
    } else {
        Vec::new()
    };
    if want_vectors {
        for i in 0..n {
            basis_t[i * n + i] = ONE;
        }
    }
    let basis = want_vectors.then(|| write(&mut basis_t, n));
    reduce_to_hessenberg(write(&mut a, n), basis)?;

    let mut rotations = filled_workspace(n, (0., ZERO))?;
    let mut high = n;
    let mut iterations = 0;
    while high > 1 {
        let mut low = high - 1;
        while low > 0 && !can_deflate(&a, n, low) {
            low -= 1;
        }
        if low > 0 {
            a[low * n + low - 1] = ZERO;
        }
        if low == high - 1 {
            high -= 1;
            iterations = 0;
            continue;
        }
        iterations += 1;
        if iterations > 100 * (high - low) {
            return Err(LapackError::NoConvergence);
        }
        let bottom = high - 1;
        let mut shift = wilkinson_shift(&a, n, bottom);
        if iterations % 20 == 0 {
            let step = magnitude(a[bottom * n + bottom - 1]);
            shift = a[bottom * n + bottom] + C::new(0.75 * step, 0.5 * step);
        }
        // Below the cache crossover the immediate updates are cheaper.
        // Deflated blocks have no effect on a values-only result.
        let first = if want_vectors { 0 } else { low };
        let defer = high - first > 160;
        for p in low..bottom {
            let (first_col, x, y) = if p == low {
                (low, a[low * n + low] - shift, a[(low + 1) * n + low])
            } else {
                (p - 1, a[p * n + p - 1], a[(p + 1) * n + p - 1])
            };
            let (c, s) = rotation(x, y);
            left_rotate(
                &mut a,
                n,
                p,
                first_col,
                if want_vectors { n } else { high },
                c,
                s,
            );
            if p != low {
                a[(p + 1) * n + p - 1] = ZERO;
            }
            // The next bulge only depends on rows p through p+2.
            let start = if defer { p } else { first };
            for row in a[start * n..(p + 3).min(high) * n].chunks_exact_mut(n) {
                rotate_pair(row, p, c, s);
            }
            rotations[p] = (c, s);
            if want_vectors {
                rotate_basis_columns(&mut basis_t, n, p, c, s);
            }
        }
        if defer {
            finish_rotations(&mut a, n, first, low, &rotations[..bottom]);
        }
    }
    if want_vectors {
        for i in 1..n {
            for j in 0..i {
                basis_t.swap(i * n + j, j * n + i);
            }
        }
    }
    Ok((a, basis_t))
}

fn can_deflate(a: &[C], n: usize, i: usize) -> bool {
    let j = i - 1;
    let sub = magnitude(a[i * n + j]);
    if sub == 0. {
        return true;
    }
    let (d1, d2) = (a[j * n + j], a[i * n + i]);
    let epsilon = f64::EPSILON;
    if sub > epsilon * (magnitude(d1) + magnitude(d2)) {
        return false;
    }
    // A small subdiagonal can still matter when its partner above the
    // diagonal is large. Test that product using a common scale.
    let sup = magnitude(a[j * n + i]);
    let (ab, ba) = (sub.max(sup), sub.min(sup));
    let (u, v) = (magnitude(d2), magnitude(d1 - d2));
    let (aa, bb) = (u.max(v), u.min(v));
    let scale = aa + ab;
    ba * (ab / scale) <= epsilon * (bb * (aa / scale))
}

fn wilkinson_shift(a: &[C], n: usize, i: usize) -> C {
    let j = i - 1;
    let (x, y, z, w) = (a[j * n + j], a[j * n + i], a[i * n + j], a[i * n + i]);
    let scale = component(x)
        .max(component(y))
        .max(component(z))
        .max(component(w));
    if scale == 0. {
        return ZERO;
    }
    let (x, y, z, w) = (
        divide_real(x, scale),
        divide_real(y, scale),
        divide_real(z, scale),
        divide_real(w, scale),
    );
    let half_diff = scale_real(x - w, 0.5);
    let product = y * z;
    // Use the larger of half_diff ± sqrt(discriminant) as the divisor
    // to avoid subtracting nearly equal eigenvalues near the shift.
    let sqrt = complex_sqrt(half_diff * half_diff + product);
    let (plus, minus) = (half_diff + sqrt, half_diff - sqrt);
    let divisor = if magnitude(plus) >= magnitude(minus) {
        plus
    } else {
        minus
    };
    if divisor == ZERO {
        scale_real(w, scale)
    } else {
        scale_real(w - product / divisor, scale)
    }
}

fn complex_sqrt(a: C) -> C {
    let abs = magnitude(a);
    if abs == 0. {
        return ZERO;
    }
    let t = abs.sqrt() * (0.5 * (1. + a.re.abs() / abs)).sqrt();
    if a.re >= 0. {
        C::new(t, a.im / (2. * t))
    } else {
        C::new(a.im.abs() / (2. * t), t.copysign(a.im))
    }
}

type EigenvectorPair = (Option<Vec<C>>, Option<Vec<C>>);

fn eigenvectors(
    form: &[C],
    basis: &[C],
    n: usize,
    job: GeneralEigenvectors,
) -> Result<EigenvectorPair, LapackError> {
    let left = matches!(job, GeneralEigenvectors::Left | GeneralEigenvectors::Both)
        .then(|| backsolve(form, basis, n, true))
        .transpose()?;
    let right = matches!(job, GeneralEigenvectors::Right | GeneralEigenvectors::Both)
        .then(|| backsolve(form, basis, n, false))
        .transpose()?;
    Ok((left, right))
}

fn backsolve(form: &[C], basis: &[C], n: usize, left: bool) -> Result<Vec<C>, LapackError> {
    let mut result = filled_workspace(square_len(n)?, ZERO)?;
    let mut x = filled_workspace(n, ZERO)?;

    for j in 0..n {
        x.fill(ZERO);
        x[j] = ONE;
        let lambda = form[j * n + j];
        let min = (f64::EPSILON * magnitude(lambda)).max(f64::MIN_POSITIVE);
        let steps = if left { n - j - 1 } else { j };
        for offset in 1..=steps {
            let i = if left { j + offset } else { j - offset };
            let mut d = form[i * n + i] - lambda;
            let mut sum = ZERO;
            if left {
                d = d.conj();
                for k in j..i {
                    sum = sum + form[k * n + i].conj() * x[k];
                }
            } else {
                for k in i + 1..=j {
                    sum = sum + form[i * n + k] * x[k];
                }
            }
            if magnitude(d) < min {
                d = C::new(min, 0.);
            }
            if magnitude(sum) > magnitude(d) * 1e100 {
                let factor = (magnitude(d) * 1e100) / magnitude(sum);
                for value in &mut x {
                    *value = scale_real(*value, factor);
                }
                sum = scale_real(sum, factor);
            }
            x[i] = -sum / d;
        }
        normalize(&mut x)?;
        for (i, &value) in x.iter().enumerate() {
            result[i * n + j] = value;
        }
    }
    let mut result = product(basis, &result, n)?;
    normalize_columns(&mut result, n)?;
    Ok(result)
}

fn normalize(vector: &mut [C]) -> Result<(), LapackError> {
    let norm = vector.norm();
    if norm == 0. || !norm.is_finite() {
        return Err(LapackError::NoConvergence);
    }
    for value in vector {
        *value = divide_real(*value, norm);
    }
    Ok(())
}

fn normalize_columns(matrix: &mut [C], n: usize) -> Result<(), LapackError> {
    let mut column = filled_workspace(n, ZERO)?;
    for j in 0..n {
        for i in 0..n {
            column[i] = matrix[i * n + j];
        }
        normalize(&mut column)?;
        for i in 0..n {
            matrix[i * n + j] = column[i];
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "x86", target_arch = "x86_64"))]
#[test]
fn schur_simd_matches_portable_on_unaligned_tails() {
    use crate::backend::x86::Cpu;
    for cpu in [Cpu::avx2(), Cpu::avx512()].into_iter().flatten() {
        for n in 0..=35 {
            let mut x = (0..n + 2)
                .map(|i| C::new((i as f64).sin(), i as f64 - 7.5))
                .collect::<Vec<_>>();
            let mut y = x.iter().rev().copied().collect::<Vec<_>>();
            let (mut a, mut b) = (x.clone(), y.clone());
            let s = C::new(0.36, -0.48);
            super::symmetric_eigen::rotate_complex64(0.8, s, &mut a[1..=n], &mut b[1..=n]);
            blas_rust_x86::eigen::rotate(
                cpu,
                0.8,
                [s.re, s.im],
                bytemuck::cast_slice_mut(&mut x[1..=n]),
                bytemuck::cast_slice_mut(&mut y[1..=n]),
            );
            assert_eq!(x, a);
            assert_eq!(y, b);
        }
    }
}
