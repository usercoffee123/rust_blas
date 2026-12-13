//! Complex Schur forms and nonsymmetric eigensystems.

use super::{complex_qr, getrf, getrs, LapackError, LapackScalar};
use crate::{
    level2::gemv, level3::gemm, Complex32, Complex64, MatrixMut, MatrixRef, Transpose, Vector,
};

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
    let mut tau = allocate(n, ZERO)?;
    complex_qr::geqrf(write(&mut left, n), &mut tau)?;
    let mut triangular = allocate(square_len(n)?, ZERO)?;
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
    let mut beta = allocate(n, ONE)?;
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

fn allocate<T: Copy>(len: usize, initial: T) -> Result<Vec<T>, LapackError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| LapackError::WorkspaceAllocation)?;
    values.resize(len, initial);
    Ok(values)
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
    let mut result = allocate(square_len(n)?, ZERO)?;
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
    let mut c = allocate(square_len(n)?, ZERO)?;
    gemm(
        ONE,
        read(a, n),
        Transpose::None,
        read(b, n),
        Transpose::None,
        ZERO,
        write(&mut c, n),
    )
    .expect("square product dimensions agree");
    Ok(c)
}

fn diagonal(a: &[C], n: usize) -> Result<Vec<C>, LapackError> {
    let mut values = allocate(n, ZERO)?;
    for (i, value) in values.iter_mut().enumerate() {
        *value = a[i * n + i];
    }
    Ok(values)
}

fn magnitude(value: C) -> f64 {
    value.re.hypot(value.im)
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
    let length = abs_a.hypot(magnitude(b));
    let phase = if abs_a == 0. {
        ONE
    } else {
        divide_real(a, abs_a)
    };
    (abs_a / length, phase * divide_real(b.conj(), length))
}

fn left_rotate(a: &mut [C], n: usize, p: usize, first_col: usize, c: f64, s: C) {
    let (head, tail) = a.split_at_mut((p + 1) * n);
    let upper = &mut head[p * n + first_col..];
    let lower = &mut tail[first_col..n];
    for (x, y) in upper.iter_mut().zip(lower) {
        let old = *x;
        *x = scale_real(old, c) + s * *y;
        *y = scale_real(*y, c) - s.conj() * old;
    }
}

fn right_rotate(a: &mut [C], n: usize, p: usize, rows: usize, c: f64, s: C) {
    for row in a[..rows * n].chunks_exact_mut(n) {
        let (x, y) = (row[p], row[p + 1]);
        row[p] = scale_real(x, c) + y * s.conj();
        row[p + 1] = scale_real(y, c) - x * s;
    }
}

fn schur(mut a: Vec<C>, n: usize, want_vectors: bool) -> Result<(Vec<C>, Vec<C>), LapackError> {
    let mut vectors = if want_vectors {
        allocate(square_len(n)?, ZERO)?
    } else {
        Vec::new()
    };
    if want_vectors {
        for i in 0..n {
            vectors[i * n + i] = ONE;
        }
    }
    for j in 0..n.saturating_sub(2) {
        for p in (j + 1..n - 1).rev() {
            if a[(p + 1) * n + j] == ZERO {
                continue;
            }
            let (c, s) = rotation(a[p * n + j], a[(p + 1) * n + j]);
            left_rotate(&mut a, n, p, j, c, s);
            a[(p + 1) * n + j] = ZERO;
            right_rotate(&mut a, n, p, n, c, s);
            if want_vectors {
                right_rotate(&mut vectors, n, p, n, c, s);
            }
        }
    }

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
        for p in low..bottom {
            let (first_col, x, y) = if p == low {
                (low, a[low * n + low] - shift, a[(low + 1) * n + low])
            } else {
                (p - 1, a[p * n + p - 1], a[(p + 1) * n + p - 1])
            };
            let (c, s) = rotation(x, y);
            left_rotate(&mut a, n, p, first_col, c, s);
            if p != low {
                a[(p + 1) * n + p - 1] = ZERO;
            }
            right_rotate(&mut a, n, p, (p + 3).min(high), c, s);
            if want_vectors {
                right_rotate(&mut vectors, n, p, n, c, s);
            }
        }
    }
    Ok((a, vectors))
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
    let mut result = allocate(square_len(n)?, ZERO)?;
    let mut x = allocate(n, ZERO)?;
    let mut rotated = allocate(n, ZERO)?;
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
        gemv(Transpose::None, ONE, read(basis, n), &x, ZERO, &mut rotated)
            .expect("eigenvector transformation dimensions agree");
        normalize(&mut rotated)?;
        for (i, &value) in rotated.iter().enumerate() {
            result[i * n + j] = value;
        }
    }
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
    let mut column = allocate(n, ZERO)?;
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

#[derive(Clone, Copy)]
enum Shift {
    B,
    A(C),
}

struct Pencil {
    member: Vec<C>,
    lu: Vec<C>,
    pivots: Vec<usize>,
    reduced: Vec<C>,
    shift: Shift,
    scale_a: f64,
    scale_b: f64,
    nullity_b: usize,
}

fn pencil<T: GeneralEigenScalar>(
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
) -> Result<Pencil, LapackError> {
    let n = a.rows();
    if b.shape() != (n, n) {
        return Err(LapackError::ShapeMismatch);
    }
    let (a, scale_a) = prepare(a, true)?;
    let (b, scale_b) = prepare(b, true)?;
    let len = square_len(n)?;
    let mut member = allocate(len, ZERO)?;
    let mut lu = allocate(len, ZERO)?;
    let mut pivots = allocate(n, 0)?;
    let mut reduced = allocate(len, ZERO)?;
    let mut nullity_b = 0;
    let mut last_singular = 0;

    // A regular pencil has only finitely many singular shifts. Try B,
    // then A, and then more than n distinct points on the unit circle.
    for trial in 0..n + 4 {
        let shift = match trial {
            0 => Shift::B,
            1 => Shift::A(ZERO),
            _ => {
                let angle = std::f64::consts::TAU * (trial - 2) as f64 / (n + 2) as f64;
                Shift::A(C::new(angle.cos(), angle.sin()))
            }
        };
        match shift {
            Shift::B => {
                member.copy_from_slice(&b);
                reduced.copy_from_slice(&a);
            }
            Shift::A(gamma) => {
                for (value, (&x, &y)) in member.iter_mut().zip(a.iter().zip(&b)) {
                    *value = x + gamma * y;
                }
                reduced.copy_from_slice(&b);
            }
        }
        lu.copy_from_slice(&member);
        match getrf(write(&mut lu, n), &mut pivots) {
            Ok(()) => {}
            Err(LapackError::Singular { index }) => {
                if trial == 0 {
                    // The zero pivot proves that B is singular. Zero rows of U
                    // bound the nullity from below even without column pivoting.
                    nullity_b = (0..n)
                        .filter(|&i| lu[i * n + i..(i + 1) * n].iter().all(|&z| z == ZERO))
                        .count()
                        .max(1);
                }
                last_singular = index;
                continue;
            }
            Err(error) => return Err(error),
        }
        let scale = max_component(&lu);
        if (0..n)
            .any(|i| magnitude(lu[i * n + i]) <= 32. * f64::EPSILON * scale * (n as f64).max(1.))
        {
            continue;
        }

        getrs(
            Transpose::None,
            read(&lu, n),
            &pivots,
            write(&mut reduced, n),
        )?;
        let max = max_component(&reduced);
        // Bound the amplification of the pencil reduction and refuse
        // a non-finite result rather than iterating on it.
        if max <= f64::EPSILON.sqrt().recip()
            && reduced.iter().all(|z| z.re.is_finite() && z.im.is_finite())
        {
            return Ok(Pencil {
                member,
                lu,
                pivots,
                reduced,
                shift,
                scale_a,
                scale_b,
                nullity_b,
            });
        }
    }
    Err(LapackError::Singular {
        index: last_singular,
    })
}

fn reveal_infinite(beta: &mut [C], nullity: usize) {
    let zeros = beta.iter().filter(|&&z| z == ZERO).count();
    let missing = nullity.saturating_sub(zeros);
    if missing == 0 {
        return;
    }
    let tol = max_component(beta) * f64::EPSILON * 16. * beta.len() as f64;
    // Use the pivot evidence to limit the correction. Other small denominators
    // may represent finite eigenvalues of large magnitude.
    for _ in 0..missing {
        let Some(value) = beta
            .iter_mut()
            .filter(|value| **value != ZERO)
            .min_by(|a, b| magnitude(**a).total_cmp(&magnitude(**b)))
        else {
            break;
        };
        if magnitude(*value) > tol {
            break;
        }
        *value = ZERO;
    }
}
