use super::cases::{Case, Routine};
use super::fixture_data::Data;

pub(super) fn key(case: &Case) -> String {
    let n = case.n;
    match case.routine {
        Routine::Getrf => format!("lu-{n}x{n}-0x0-pivot"),
        Routine::Potrf => format!("chol-{n}x{n}-0x0-cond2"),
        Routine::Geqrf => format!("qr-{n}x{n}-0x0"),
        _ => unreachable!(),
    }
}

pub(super) fn fixture(case: &Case, data: &mut Data) -> Vec<f64> {
    let (n, ld) = (case.n, case.leading_dimension);
    let mut a = vec![0.; n * ld];
    if case.routine == Routine::Potrf {
        for i in 0..n {
            a[i * ld + i] = 2_f64.powf(-(i as f64) / (n - 1) as f64);
        }
        // Apply the same orthogonal rotations on both sides to keep condition number 2.
        let mut rotations = Vec::new();
        let mut step = 1;
        while step < n {
            for base in (0..n).step_by(step * 2) {
                for i in base..(base + step).min(n.saturating_sub(step)) {
                    let (sin, cos) = (data.next() + 0.5).sin_cos();
                    rotations.push((i, i + step, cos, sin));
                }
            }
            step *= 2;
        }
        for &(i, j, c, s) in &rotations {
            let (left, right) = a.split_at_mut(j * ld);
            for (x, y) in left[i * ld..i * ld + n].iter_mut().zip(right) {
                (*x, *y) = (c * *x - s * *y, s * *x + c * *y);
            }
        }
        for (i, j, c, s) in rotations {
            for row in a.chunks_exact_mut(ld) {
                (row[i], row[j]) = (c * row[i] - s * row[j], s * row[i] + c * row[j]);
            }
        }
    } else {
        let scale = 1. / (n as f64).sqrt();
        for (i, row) in a.chunks_exact_mut(ld).enumerate() {
            for value in &mut row[..n] {
                *value = data.next() * scale;
                let _ = data.next();
            }
            row[i] += 2.;
        }
        if case.routine == Routine::Getrf {
            let (front, last) = a.split_at_mut((n - 1) * ld);
            front[..n].swap_with_slice(&mut last[..n]);
        }
    }
    a
}
