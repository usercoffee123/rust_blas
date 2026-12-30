//! Real symmetric Householder reduction and implicit shifted QL.

use super::{finite_hypot, HermitianEigenScalar, LapackError, LapackReal, MatrixMut};
use crate::lapack::filled_workspace;

// Implicit QL with a Wilkinson shift. The last off-diagonal slot is scratch.
pub(in crate::lapack) fn tridiagonal_ql(
    diagonal: &mut [f64],
    off: &mut [f64],
    mut rotate: impl FnMut(usize, f64, f64),
) -> bool {
    for l in 0..diagonal.len() {
        for iteration in 0..=32 {
            let m = (l..diagonal.len() - 1)
                .find(|&i| {
                    off[i].abs() <= f64::EPSILON * (diagonal[i].abs() + diagonal[i + 1].abs())
                })
                .unwrap_or(diagonal.len() - 1);
            if m == l {
                break;
            }
            if iteration == 32 {
                return false;
            }
            let gap = (diagonal[l + 1] - diagonal[l]) / (2. * off[l]);
            let mut g =
                diagonal[m] - diagonal[l] + off[l] / (gap + finite_hypot(gap, 1.).copysign(gap));
            let (mut c, mut s, mut p) = (1., 1., 0.);
            let mut split = false;
            for i in (l..m).rev() {
                let f = s * off[i];
                let b = c * off[i];
                let radius = finite_hypot(f, g);
                off[i + 1] = radius;
                if radius == 0. {
                    diagonal[i + 1] -= p;
                    off[m] = 0.;
                    split = true;
                    break;
                }
                let rec = radius.recip();
                s = f * rec;
                c = g * rec;
                rotate(i, c, s);
                g = diagonal[i + 1] - p;
                let r = (diagonal[i] - g) * s + 2. * c * b;
                p = s * r;
                diagonal[i + 1] = g + p;
                g = c * r - b;
            }
            if !split {
                diagonal[l] -= p;
                off[l] = g;
                off[m] = 0.;
            }
        }
    }
    diagonal.iter().all(|x| x.is_finite())
}

fn dot<T: HermitianEigenScalar>(row: &[T], v: &[f64]) -> f64 {
    let mut sums = [0.; 4];
    let (rows, tail) = row.as_chunks::<4>();
    let (weights, remaining) = v.as_chunks::<4>();
    for (x, y) in rows.iter().zip(weights) {
        for i in 0..4 {
            sums[i] += x[i].eigen_parts().0 * y[i];
        }
    }
    tail.iter()
        .zip(remaining)
        .fold(sums.iter().sum(), |sum, (&x, &y)| {
            sum + x.eigen_parts().0 * y
        })
}

pub(super) fn solve<T: HermitianEigenScalar, const LOWER: bool>(
    a: &mut MatrixMut<'_, T>,
    vectors: &mut [T],
) -> Result<(), LapackError> {
    let n = a.rows();
    let mut diagonal = filled_workspace(n, 0.)?;
    let mut off = filled_workspace(n, 0.)?;
    let mut v = filled_workspace(n, 0_f64)?;
    let mut w = filled_workspace(n, 0_f64)?;
    let index = |i, k| if LOWER { (i, k) } else { (k, i) };
    for k in 0..n - 1 {
        let start = k + 1;
        let mut scale = 0_f64;
        for i in start..n {
            v[i] = a[index(i, k)].eigen_parts().0;
            scale = scale.max(v[i].abs());
        }
        if scale == 0. {
            continue;
        }
        // Normalize before squaring to avoid overflow and underflow.
        let mut norm = 0.;
        for entry in &mut v[start..] {
            *entry /= scale;
            norm += *entry * *entry;
        }
        let alpha = -norm.sqrt().copysign(v[start]);
        off[k] = alpha * scale;
        v[start] -= alpha;
        let inv_norm = (-alpha * v[start]).sqrt().recip();
        for i in start..n {
            v[i] *= inv_norm;
            a[index(i, k)] = T::from_eigen_parts(v[i], 0.);
        }

        // H = I - v v^T with v^T v = 2. Accumulate A v using only
        // the stored triangle, then apply H A H as a rank-two update.
        w[start..].fill(0.);
        for i in start..n {
            let row = a.row(i);
            let range = if LOWER { start..i } else { i + 1..n };
            w[i] += row[i].eigen_parts().0 * v[i] + dot(&row[range.clone()], &v[range.clone()]);
            for (dst, &x) in w[range.clone()].iter_mut().zip(&row[range]) {
                *dst += v[i] * x.eigen_parts().0;
            }
        }
        let projection = 0.5 * (start..n).map(|i| v[i] * w[i]).sum::<f64>();
        for i in start..n {
            w[i] -= projection * v[i];
        }
        for i in start..n {
            let range = if LOWER { start..i + 1 } else { i..n };
            let row = &mut a.row_mut(i)[range.clone()];
            for ((x, &u), &z) in row.iter_mut().zip(&v[range.clone()]).zip(&w[range]) {
                *x = T::from_eigen_parts(x.eigen_parts().0 - (v[i] * z + w[i] * u), 0.);
            }
        }
    }

    // Eigenvectors are stored as rows. Form Q^T from the saved reflectors
    // in reverse order. Rows above the active block are still identity.
    if !vectors.is_empty() {
        for k in (0..n - 1).rev() {
            let start = k + 1;
            for i in start..n {
                v[i] = a[index(i, k)].eigen_parts().0;
            }
            for row in vectors[start * n..].chunks_exact_mut(n) {
                let factor = dot(&row[start..], &v[start..]);
                for (x, &y) in row[start..].iter_mut().zip(&v[start..]) {
                    *x = T::from_eigen_parts(x.eigen_parts().0 - factor * y, 0.);
                }
            }
        }
    }
    for i in 0..n {
        diagonal[i] = a[(i, i)].eigen_parts().0;
    }
    if !tridiagonal_ql(&mut diagonal, &mut off, |i, c, s| {
        if !vectors.is_empty() {
            let (left, right) = vectors.split_at_mut((i + 1) * n);
            T::rotate_eigen_rows(
                T::Real::from_f64(c),
                T::from_eigen_parts(s, 0.),
                &mut left[i * n..],
                &mut right[..n],
            );
        }
    }) {
        return Err(LapackError::NoConvergence);
    }
    for i in 0..n {
        a[(i, i)] = T::from_eigen_parts(diagonal[i], 0.);
    }
    Ok(())
}
