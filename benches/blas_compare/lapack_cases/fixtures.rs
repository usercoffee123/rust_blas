//! Dense fixtures with spectra known from orthogonal transformations of a diagonal.

use super::{Data, Value};

pub(super) struct Rotations(Vec<(usize, usize, f64, f64)>);

impl Rotations {
    pub(super) fn new(n: usize, data: &mut Data) -> Self {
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
        Self(rotations)
    }

    pub(super) fn rows<T: Value>(&self, matrix: &mut [T], cols: usize) {
        for &(i, j, cos, sin) in &self.0 {
            let c = T::from_parts(cos, 0.);
            let s = T::from_parts(sin, 0.);
            let (left, right) = matrix.split_at_mut(j * cols);
            for (x, y) in left[i * cols..(i + 1) * cols].iter_mut().zip(right) {
                let (a, b) = (*x, *y);
                *x = c * a - s * b;
                *y = s * a + c * b;
            }
        }
    }

    pub(super) fn columns<T: Value>(&self, matrix: &mut [T], cols: usize) {
        for &(i, j, cos, sin) in &self.0 {
            let c = T::from_parts(cos, 0.);
            let s = T::from_parts(sin, 0.);
            for row in matrix.chunks_exact_mut(cols) {
                let (a, b) = (row[i], row[j]);
                row[i] = c * a - s * b;
                row[j] = s * a + c * b;
            }
        }
    }
}

pub(super) fn diagonal<T: Value>(
    matrix: &mut [T],
    m: usize,
    n: usize,
    values: impl Fn(usize) -> f64,
) {
    matrix.fill(T::zero());
    for i in 0..m.min(n) {
        matrix[i * n + i] = T::from_parts(values(i), 0.);
    }
}

pub(super) fn condition_value(i: usize, k: usize, condition: f64) -> f64 {
    condition.powf(-(i as f64) / (k - 1).max(1) as f64)
}

pub(super) fn clustered_value(i: usize, k: usize) -> f64 {
    // Four repeated spectral levels with small gaps between each cluster.
    1. + (i * 4 / k) as f64 * 0.1
}
