//! Condition estimation and iterative refinement for dense LU factors.

use super::{check_band_pivots, filled_workspace};
use crate::{
    lapack::{check_pivot_length, getrs, solve_triangle, LapackError, LapackReal, LapackScalar},
    level2::gemv,
    Diagonal, MatrixMut, MatrixRef, MatrixScalar, Transpose, Triangle,
};

/// Matrix norm selected for reciprocal condition estimation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConditionNorm {
    /// Maximum absolute column sum.
    One,
    /// Maximum absolute row sum.
    Infinity,
}

fn real_scalar<T: LapackScalar>(value: f64) -> T
where
    T::Real: LapackReal,
{
    T::from_real(T::Real::from_f64(value))
}

/// Estimates the reciprocal condition number of a matrix from its LU factors.
///
/// Pass the matching norm of the original (unfactored) matrix. The row
/// pivoting does not affect either supported inverse norm. The estimate
/// lies in `[0, 1]` and is zero for a singular factor. An empty matrix has
/// reciprocal condition number one.
pub fn gecon<T: LapackScalar>(
    norm: ConditionNorm,
    lu: MatrixRef<'_, T>,
    original_norm: T::Real,
) -> Result<T::Real, LapackError>
where
    T::Real: LapackReal,
{
    let n = lu.rows();
    if lu.cols() != n {
        return Err(LapackError::ShapeMismatch);
    }
    let original_norm: f64 = original_norm.into();
    if !original_norm.is_finite() || original_norm < 0. {
        return Err(LapackError::InvalidNorm);
    }
    if n == 0 {
        return Ok(T::Real::one());
    }
    if original_norm == 0. || (0..n).any(|i| lu[(i, i)] == T::zero()) {
        return Ok(T::Real::zero());
    }
    let mut work = filled_workspace(n, T::zero())?;
    let inverse_norm = estimate_one_norm(&mut work, |vector, adjoint| {
        let adjoint = adjoint != (norm == ConditionNorm::Infinity);
        let mut b = MatrixMut::new(vector, n, 1).expect("condition vector has n entries");
        if adjoint {
            solve_triangle(
                lu,
                Transpose::ConjugateTranspose,
                Triangle::Upper,
                Diagonal::NonUnit,
                b.reborrow(),
            )?;
            solve_triangle(
                lu,
                Transpose::ConjugateTranspose,
                Triangle::Lower,
                Diagonal::Unit,
                b,
            )?;
        } else {
            solve_triangle(
                lu,
                Transpose::None,
                Triangle::Lower,
                Diagonal::Unit,
                b.reborrow(),
            )?;
            solve_triangle(lu, Transpose::None, Triangle::Upper, Diagonal::NonUnit, b)?;
        }
        Ok(())
    })?;
    let reciprocal = if !inverse_norm.is_finite() || inverse_norm == 0. {
        0.
    } else if original_norm >= inverse_norm {
        (1. / original_norm) / inverse_norm
    } else {
        (1. / inverse_norm) / original_norm
    };
    Ok(T::Real::from_f64(reciprocal.min(1.)))
}

// Hager-style one-norm estimation. The action and its adjoint can both
// be applied through solves, with no explicit inverse.
fn estimate_one_norm<T: LapackScalar>(
    vector: &mut [T],
    mut apply: impl FnMut(&mut [T], bool) -> Result<(), LapackError>,
) -> Result<f64, LapackError>
where
    T::Real: LapackReal,
{
    let n = vector.len();
    vector.fill(real_scalar::<T>(1. / n as f64));
    let mut previous = None;
    let mut best = 0.;
    for _ in 0..8 {
        apply(vector, false)?;
        let norm: f64 = vector
            .iter()
            .map(|&value| value.euclidean_magnitude())
            .sum();
        if !norm.is_finite() {
            return Ok(f64::INFINITY);
        }
        if norm <= best {
            break;
        }
        best = norm;
        for value in vector.iter_mut() {
            let magnitude = value.euclidean_magnitude();
            *value = if magnitude == 0. {
                T::one()
            } else if real_scalar::<T>(magnitude)
                .euclidean_magnitude()
                .is_finite()
            {
                *value / real_scalar::<T>(magnitude)
            } else {
                // Complex components may fit when their Euclidean length
                // is above the component type's maximum.
                (*value / real_scalar::<T>(magnitude * 0.5)) * real_scalar::<T>(0.5)
            };
        }
        apply(vector, true)?;
        let mut pivot = 0;
        let mut largest = 0.;
        for (index, &entry) in vector.iter().enumerate() {
            let magnitude = entry.euclidean_magnitude();
            if !magnitude.is_finite() {
                return Ok(f64::INFINITY);
            }
            if magnitude > largest {
                largest = magnitude;
                pivot = index;
            }
        }
        if previous == Some(pivot) {
            break;
        }
        previous = Some(pivot);
        vector.fill(T::zero());
        vector[pivot] = T::one();
    }

    // An alternating probe helps catch matrices missed by the uniform
    // starting vector and the coordinate iterations.
    if n > 1 {
        for (i, value) in vector.iter_mut().enumerate() {
            let sign = if i % 2 == 0 { 1. } else { -1. };
            *value = real_scalar::<T>(sign * (1. + i as f64 / (n - 1) as f64));
        }
        apply(vector, false)?;
        let norm: f64 = vector
            .iter()
            .map(|&value| value.euclidean_magnitude())
            .sum();
        if !norm.is_finite() {
            return Ok(f64::INFINITY);
        }
        best = best.max(norm / (1.5 * n as f64));
    }
    Ok(best)
}

/// Refines a dense solution using the original matrix and reusable LU factors.
///
/// On input, `solution` holds an approximate X for `op(A) × X = B`.
/// Refinement uses residuals formed by GEMV and corrections solved with
/// [`getrs`]. On return, `berr` contains the componentwise relative backward
/// error for each RHS, and `ferr` contains an estimated normwise relative
/// forward-error bound. Both output slices have one entry per RHS.
#[allow(clippy::too_many_arguments)]
pub fn gerfs<T: LapackScalar>(
    op: Transpose,
    original: MatrixRef<'_, T>,
    lu: MatrixRef<'_, T>,
    pivots: &[usize],
    rhs: MatrixRef<'_, T>,
    mut solution: MatrixMut<'_, T>,
    ferr: &mut [T::Real],
    berr: &mut [T::Real],
) -> Result<(), LapackError>
where
    T::Real: LapackReal,
{
    let n = original.rows();
    let columns = rhs.cols();
    if original.shape() != (n, n)
        || lu.shape() != (n, n)
        || rhs.rows() != n
        || solution.shape() != rhs.shape()
        || ferr.len() != columns
        || berr.len() != columns
    {
        return Err(LapackError::ShapeMismatch);
    }
    check_pivot_length(n, pivots.len())?;
    check_band_pivots(pivots, n)?;
    if n == 0 || columns == 0 {
        ferr.fill(T::Real::zero());
        berr.fill(T::Real::zero());
        return Ok(());
    }
    for i in 0..n {
        if lu[(i, i)] == T::zero() {
            return Err(LapackError::Singular { index: i });
        }
    }

    let mut x = filled_workspace(n, T::zero())?;
    let mut residual = filled_workspace(n, T::zero())?;
    let mut weights = filled_workspace(n, 0.)?;
    let epsilon: f64 = T::Real::epsilon().into();
    let safe1 = (n as f64 + 1.) * T::Real::minimum_normal().into();
    let safe2 = safe1 / epsilon;
    for column in 0..columns {
        for (i, value) in x.iter_mut().enumerate() {
            *value = solution[(i, column)];
        }

        let mut previous = f64::INFINITY;
        let mut iterations = 0;
        loop {
            for (i, value) in residual.iter_mut().enumerate() {
                *value = rhs[(i, column)];
            }
            gemv(op, -T::one(), original, &x, T::one(), &mut residual)
                .expect("refinement operands have matching shapes");

            let mut backward: f64 = 0.;
            for i in 0..n {
                let mut denominator = rhs[(i, column)].euclidean_magnitude();
                for (j, &value) in x.iter().enumerate() {
                    let a = if op == Transpose::None {
                        original[(i, j)]
                    } else {
                        original[(j, i)]
                    };
                    denominator += a.euclidean_magnitude() * value.euclidean_magnitude();
                }
                let numerator = residual[i].euclidean_magnitude();
                let safety = if denominator <= safe2 && (numerator != 0. || denominator != 0.) {
                    safe1
                } else {
                    0.
                };
                let ratio = if denominator == 0. && numerator == 0. {
                    0.
                } else {
                    (numerator + safety) / (denominator + safety)
                };
                backward = backward.max(ratio);
                weights[i] = numerator + (n as f64 + 1.) * epsilon * denominator + safety;
            }

            if iterations == 5 || backward <= epsilon || backward * 2. > previous {
                berr[column] = T::Real::from_f64(backward);
                break;
            }

            getrs(
                op,
                lu,
                pivots,
                MatrixMut::new(&mut residual, n, 1).expect("n residual entries"),
            )?;
            for (value, &correction) in x.iter_mut().zip(&residual) {
                *value = *value + correction;
            }
            previous = backward;
            iterations += 1;
        }

        // Estimate ||inv(op(A)) * diag(weights)||∞ through the 1-norm
        // of its adjoint. Scaling in its forward and adjoint actions is
        // on opposite sides of the same factored solve.
        let forward = estimate_one_norm(&mut residual, |vector, adjoint| {
            if adjoint {
                weight_vector(vector, &weights);
                getrs(
                    op,
                    lu,
                    pivots,
                    MatrixMut::new(vector, n, 1).expect("n error vector entries"),
                )?;
            } else {
                solve_adjoint(op, lu, pivots, vector)?;
                weight_vector(vector, &weights);
            }
            Ok(())
        })?;
        let x_norm = x
            .iter()
            .map(|&value| value.euclidean_magnitude())
            .fold(0., f64::max);
        ferr[column] = T::Real::from_f64(if x_norm == 0. {
            forward
        } else {
            forward / x_norm
        });
        for (i, &value) in x.iter().enumerate() {
            solution[(i, column)] = value;
        }
    }
    Ok(())
}

fn weight_vector<T: LapackScalar>(vector: &mut [T], weights: &[f64])
where
    T::Real: LapackReal,
{
    for (entry, &weight) in vector.iter_mut().zip(weights) {
        *entry = *entry * real_scalar::<T>(weight);
    }
}

fn solve_adjoint<T: LapackScalar>(
    op: Transpose,
    lu: MatrixRef<'_, T>,
    pivots: &[usize],
    vector: &mut [T],
) -> Result<(), LapackError> {
    let n = vector.len();
    let adjoint = match op {
        Transpose::None => Transpose::ConjugateTranspose,
        Transpose::ConjugateTranspose => Transpose::None,
        // The adjoint of Aᵀ is conjugation without transposition.
        Transpose::Transpose => {
            for entry in &mut *vector {
                *entry = entry.conj();
            }
            Transpose::None
        }
    };
    getrs(
        adjoint,
        lu,
        pivots,
        MatrixMut::new(vector, n, 1).expect("n error vector entries"),
    )?;
    if op == Transpose::Transpose {
        for entry in vector {
            *entry = entry.conj();
        }
    }
    Ok(())
}
