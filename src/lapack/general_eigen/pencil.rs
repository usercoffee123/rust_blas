//! Reduction of a generalized eigenvalue pencil to a standard problem.

use super::{
    filled_workspace, magnitude, max_component, prepare, read, square_len, write,
    GeneralEigenScalar, LapackError, MatrixRef, Transpose, C, ZERO,
};
use crate::lapack::{getrf, getrs};

#[derive(Clone, Copy)]
pub(super) enum Shift {
    B,
    A(C),
}

pub(super) struct Pencil {
    pub(super) member: Vec<C>,
    pub(super) lu: Vec<C>,
    pub(super) pivots: Vec<usize>,
    pub(super) reduced: Vec<C>,
    pub(super) shift: Shift,
    pub(super) scale_a: f64,
    pub(super) scale_b: f64,
    pub(super) nullity_b: usize,
}

pub(super) fn pencil<T: GeneralEigenScalar>(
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
    let mut member = filled_workspace(len, ZERO)?;
    let mut lu = filled_workspace(len, ZERO)?;
    let mut pivots = filled_workspace(n, 0)?;
    let mut reduced = filled_workspace(len, ZERO)?;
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

pub(super) fn reveal_infinite(beta: &mut [C], nullity: usize) {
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
