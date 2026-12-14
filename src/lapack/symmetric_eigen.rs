//! Symmetric and Hermitian eigenproblems using scaled Jacobi rotations.

use super::{resize_workspace, LapackError, LapackReal};
use crate::{rotation, Complex32, Complex64, MatrixMut, MatrixScalar, Triangle};

/// Whether a symmetric or Hermitian eigenproblem also computes eigenvectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Eigenvectors {
    /// Return only eigenvalues, using the selected triangle as temporary storage.
    ValuesOnly,
    /// Overwrite the matrix with orthonormal eigenvectors in its columns.
    Compute,
}

/// A scalar supported by the symmetric and Hermitian eigensolvers.
pub trait HermitianEigenScalar: MatrixScalar<Real: LapackReal> {
    #[doc(hidden)]
    fn eigen_parts(self) -> (f64, f64);
    #[doc(hidden)]
    fn from_eigen_parts(re: f64, im: f64) -> Self;
    #[doc(hidden)]
    fn eigen_magnitude(self) -> f64;
    #[doc(hidden)]
    fn rotate_eigen_rows(c: Self::Real, s: Self, left: &mut [Self], right: &mut [Self]);
}

macro_rules! real_scalar {
    ($ty:ty) => {
        impl HermitianEigenScalar for $ty {
            #[inline]
            fn eigen_parts(self) -> (f64, f64) {
                (f64::from(self), 0.)
            }

            #[inline]
            fn from_eigen_parts(re: f64, _: f64) -> Self {
                re as Self
            }

            #[inline]
            fn eigen_magnitude(self) -> f64 {
                f64::from(self.abs())
            }

            #[inline]
            fn rotate_eigen_rows(c: Self, s: Self, left: &mut [Self], right: &mut [Self]) {
                rotation::rotate(c, -s, left, right).expect("rotation rows have the same length");
            }
        }
    };
}

real_scalar!(f32);
real_scalar!(f64);

macro_rules! complex_scalar {
    ($ty:ty, $real:ty) => {
        impl HermitianEigenScalar for $ty {
            #[inline]
            fn eigen_parts(self) -> (f64, f64) {
                (f64::from(self.re), f64::from(self.im))
            }

            #[inline]
            fn from_eigen_parts(re: f64, im: f64) -> Self {
                Self::new(re as $real, im as $real)
            }

            #[inline]
            fn eigen_magnitude(self) -> f64 {
                f64::from(self.re).hypot(f64::from(self.im))
            }

            #[inline]
            fn rotate_eigen_rows(c: $real, s: Self, left: &mut [Self], right: &mut [Self]) {
                let c = Self::from_real(c);
                let adjoint = s.conj();
                for (x, y) in left.iter_mut().zip(right) {
                    let (old_x, old_y) = (*x, *y);
                    *x = c * old_x - adjoint * old_y;
                    *y = c * old_y + s * old_x;
                }
            }
        }
    };
}

complex_scalar!(Complex32, f32);
complex_scalar!(Complex64, f64);

/// Computes the eigenvalues, and optionally eigenvectors, of a real
/// symmetric matrix. Only the selected triangle is read.
///
/// Eigenvalues are written in ascending order. When requested, column
/// `i` of the output matrix is an orthonormal eigenvector for
/// `values[i]`. Row padding is preserved. The values-only path
/// uses the selected triangle as scratch.
pub fn syev<T>(
    triangle: Triangle,
    job: Eigenvectors,
    a: MatrixMut<'_, T>,
    values: &mut [T],
) -> Result<(), LapackError>
where
    T: LapackReal + HermitianEigenScalar,
{
    heev(triangle, job, a, values)
}

/// Computes the eigenvalues, and optionally eigenvectors, of a Hermitian
/// matrix. Only the selected triangle and real diagonal parts are read.
///
/// Eigenvalues are written in ascending order. When requested, column
/// `i` of the output matrix is an orthonormal eigenvector for
/// `values[i]`. Row padding is preserved. The values-only path
/// uses the selected triangle as scratch. A finite input whose
/// eigenvalues overflow the result type can produce signed infinities.
///
/// Nonfinite data in the selected input returns an error before modifying
/// the buffers. If rotations fail to converge, the matrix may contain
/// an intermediate transform and `values` remains unchanged.
pub fn heev<T: HermitianEigenScalar>(
    triangle: Triangle,
    job: Eigenvectors,
    a: MatrixMut<'_, T>,
    values: &mut [T::Real],
) -> Result<(), LapackError> {
    heev_with_workspace(triangle, job, a, values, &mut Vec::new(), &mut Vec::new())
}

pub(crate) fn heev_with_workspace<T: HermitianEigenScalar>(
    triangle: Triangle,
    job: Eigenvectors,
    mut a: MatrixMut<'_, T>,
    values: &mut [T::Real],
    vectors: &mut Vec<T>,
    indices: &mut Vec<usize>,
) -> Result<(), LapackError> {
    let n = a.rows();
    if a.cols() != n || values.len() != n {
        return Err(LapackError::ShapeMismatch);
    }
    let (magnitude, diagonal) = input_scale(&a, triangle)?;
    if job == Eigenvectors::Compute {
        let len = n.checked_mul(n).ok_or(LapackError::WorkspaceAllocation)?;
        resize_workspace(vectors, len, T::zero())?;
        resize_workspace(indices, n, 0)?;
        vectors.fill(T::zero());
        for i in 0..n {
            vectors[i * n + i] = T::one();
        }
        for (index, entry) in indices.iter_mut().enumerate() {
            *entry = index;
        }
    } else {
        vectors.clear();
    }

    // Preserve already diagonal matrices exactly, including small
    // eigenvalues beside a diagonal entry of very large magnitude.
    let scale = if diagonal {
        1.
    } else {
        let epsilon: f64 = T::Real::epsilon().into();
        let low = T::Real::minimum_normal().into() / epsilon;
        let high = 1. / T::Real::minimum_normal().into() / (n as f64).max(1.);
        if magnitude < low {
            magnitude / low
        } else if magnitude > high {
            magnitude / high
        } else {
            1.
        }
    };

    match triangle {
        Triangle::Lower => {
            normalize::<T, true>(&mut a, scale);
            if !diagonal {
                jacobi::<T, true>(&mut a, vectors)?;
            }
        }
        Triangle::Upper => {
            normalize::<T, false>(&mut a, scale);
            if !diagonal {
                jacobi::<T, false>(&mut a, vectors)?;
            }
        }
    }

    if job == Eigenvectors::Compute {
        indices.sort_unstable_by(|&i, &j| {
            let x: f64 = a[(i, i)].real().into();
            x.total_cmp(&a[(j, j)].real().into()).then(i.cmp(&j))
        });
        for (i, &original) in indices.iter().enumerate() {
            values[i] = T::Real::from_f64(a[(original, original)].real().into() * scale);
        }
        for row in 0..n {
            for (value, &original) in a.row_mut(row).iter_mut().zip(indices.iter()) {
                *value = vectors[original * n + row];
            }
        }
    } else {
        for (i, value) in values.iter_mut().enumerate() {
            *value = T::Real::from_f64(a[(i, i)].real().into() * scale);
        }
        values.sort_unstable_by(|&x, &y| {
            let x: f64 = x.into();
            x.total_cmp(&y.into())
        });
    }
    Ok(())
}

fn input_scale<T: HermitianEigenScalar>(
    a: &MatrixMut<'_, T>,
    triangle: Triangle,
) -> Result<(f64, bool), LapackError> {
    let mut largest = 0.0_f64;
    let mut diagonal = true;
    for i in 0..a.rows() {
        let diag: f64 = a[(i, i)].real().into();
        if !diag.is_finite() {
            return Err(LapackError::NonFiniteInput);
        }
        largest = largest.max(diag.abs());
        let row = a.row(i);
        let off = match triangle {
            Triangle::Lower => &row[..i],
            Triangle::Upper => &row[i + 1..],
        };
        for &value in off {
            let (re, im) = value.eigen_parts();
            if !re.is_finite() || !im.is_finite() {
                return Err(LapackError::NonFiniteInput);
            }
            let component = re.abs().max(im.abs());
            largest = largest.max(component);
            diagonal &= component == 0.;
        }
    }
    Ok((largest, diagonal))
}

fn normalize<T: HermitianEigenScalar, const LOWER: bool>(a: &mut MatrixMut<'_, T>, scale: f64) {
    for i in 0..a.rows() {
        let row = a.row_mut(i);
        row[i] = T::from_eigen_parts(row[i].real().into() / scale, 0.);
        if scale != 1. {
            let off = if LOWER {
                &mut row[..i]
            } else {
                &mut row[i + 1..]
            };
            for value in off {
                let (re, im) = value.eigen_parts();
                *value = T::from_eigen_parts(re / scale, im / scale);
            }
        }
    }
}

fn jacobi<T: HermitianEigenScalar, const LOWER: bool>(
    a: &mut MatrixMut<'_, T>,
    vectors: &mut [T],
) -> Result<(), LapackError> {
    let n = a.rows();
    let epsilon: f64 = T::Real::epsilon().into();
    for sweep in 0..64 {
        // Deferring small rotations in the first few sweeps reduces
        // work while large rotations are still mixing the whole matrix.
        let threshold = if sweep < 3 {
            let mut largest = 0.0_f64;
            for i in 0..n {
                let row = a.row(i);
                let active = if LOWER { &row[..i] } else { &row[i + 1..] };
                for &value in active {
                    largest = largest.max(value.eigen_magnitude());
                }
            }
            largest / (4. * n as f64)
        } else {
            0.
        };

        let mut changed = false;
        for p in 0..n {
            for q in p + 1..n {
                let off = if LOWER { a[(q, p)].conj() } else { a[(p, q)] };
                let radius = off.eigen_magnitude();
                let app: f64 = a[(p, p)].real().into();
                let aqq: f64 = a[(q, q)].real().into();
                if radius <= threshold || radius <= epsilon * app.abs().min(aqq.abs()) {
                    continue;
                }
                changed = true;

                let gap = (aqq - app) * 0.5;
                let tangent = radius.copysign(gap) / (gap.abs() + gap.hypot(radius));
                let cosine = 1. / (1. + tangent * tangent).sqrt();
                let (re, im) = off.eigen_parts();
                // Normalize the phase without reciprocating a tiny radius.
                let component = re.abs().max(im.abs());
                let (u, v) = (re / component, im / component);
                let sine_scale = cosine * tangent / u.hypot(v);
                let sine = T::from_eigen_parts(u * sine_scale, v * sine_scale);
                let cosine = T::Real::from_f64(cosine);

                rotate_matrix::<T, LOWER>(a, p, q, cosine, sine);
                a[(p, p)] = T::from_eigen_parts(app - tangent * radius, 0.);
                a[(q, q)] = T::from_eigen_parts(aqq + tangent * radius, 0.);
                a[if LOWER { (q, p) } else { (p, q) }] = T::zero();

                if !vectors.is_empty() {
                    let (left, right) = vectors.split_at_mut(q * n);
                    T::rotate_eigen_rows(
                        cosine,
                        sine,
                        &mut left[p * n..(p + 1) * n],
                        &mut right[..n],
                    );
                }
            }
        }
        if !changed && threshold == 0. {
            return Ok(());
        }
    }
    Err(LapackError::NoConvergence)
}

fn rotate_matrix<T: HermitianEigenScalar, const LOWER: bool>(
    a: &mut MatrixMut<'_, T>,
    p: usize,
    q: usize,
    c: T::Real,
    s: T,
) {
    let n = a.rows();
    // For the part stored in two contiguous rows we rotate the adjoints
    // of the two columns. The sine coefficient is conjugated accordingly.
    let range = if LOWER { 0..p } else { q + 1..n };
    let stride = a.row_stride();
    let (left, right) = a.backing_slice_mut().split_at_mut(q * stride);
    T::rotate_eigen_rows(
        c,
        s.conj(),
        &mut left[p * stride + range.start..p * stride + range.end],
        &mut right[range],
    );

    // Between the pivot indices one entry lies on each side of the
    // diagonal. The conjugate partner goes back to its stored location.
    let c = T::from_real(c);
    let s_h = s.conj();
    for k in p + 1..q {
        let (x, y) = if LOWER {
            (a[(k, p)], a[(q, k)].conj())
        } else {
            (a[(p, k)].conj(), a[(k, q)])
        };
        let (new_x, new_y) = (c * x - s_h * y, c * y + s * x);
        if LOWER {
            a[(k, p)] = new_x;
            a[(q, k)] = new_y.conj();
        } else {
            a[(p, k)] = new_x.conj();
            a[(k, q)] = new_y;
        }
    }

    // The remaining entries are both stored in column order.
    let range = if LOWER { q + 1..n } else { 0..p };
    for k in range {
        let row = a.row_mut(k);
        let (x, y) = (row[p], row[q]);
        row[p] = c * x - s_h * y;
        row[q] = c * y + s * x;
    }
}
