//! Scalar preparation for the FP64 streaming solves.
#![forbid(unsafe_code)]

// Upper and narrow solves require normal reciprocals. The wide lower solve
// also accepts finite normal diagonals whose reciprocals are subnormal.
fn supported(d: f64, normal_reciprocal: bool) -> bool {
    d.is_normal() && (!normal_reciprocal || d.abs() <= 1.0 / f64::MIN_POSITIVE)
}

pub(super) fn narrow_supported(m: usize, a: &[f64], lda: usize) -> bool {
    (0..m).all(|i| supported(a[i * lda + i], true))
}

pub(super) fn inverse_diagonal(
    a: &[f64],
    lda: usize,
    unit: bool,
    upper: bool,
    out: &mut [f64],
) -> bool {
    if unit {
        out.fill(1.);
        return true;
    }
    for (i, dst) in out.iter_mut().enumerate() {
        let d = a[i * lda + i];
        if !supported(d, upper) {
            return false;
        }
        *dst = d.recip();
    }
    true
}

// Each eight-row panel reserves m vectors, of which the kernel consumes
// only the prefix through the last live row.
pub(super) fn pack_lower(m: usize, a: &[f64], lda: usize, left: &mut [f64]) {
    for i in (0..m).step_by(8) {
        let end = (i + 8).min(m);
        let start = i * m;
        for (p, column) in left[start..start + end * 8].chunks_exact_mut(8).enumerate() {
            for (r, value) in column.iter_mut().enumerate() {
                let row = i + r;
                *value = if row < end && p < row {
                    a[row * lda + p]
                } else {
                    0.
                };
            }
        }
    }
}

// SME transposes the off-diagonal rectangle. Place the diagonal vectors
// immediately after that rectangle, in backward substitution order.
pub(super) fn pack_upper_diagonal(m: usize, a: &[f64], lda: usize, left: &mut [f64]) {
    for first in (0..m).step_by(8) {
        let rows = (m - first).min(8);
        let i = m - first - rows;
        let start = first * (first + 8) / 2 + first * 8;
        let panel = &mut left[start..start + rows * 8];
        for (col, values) in panel.chunks_exact_mut(8).rev().enumerate() {
            for (r, value) in values[..col].iter_mut().enumerate() {
                *value = a[(i + r) * lda + i + col];
            }
            values[col..].fill(0.);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_diagonal_limits() {
        let mut out = [0.; 2];
        assert!(inverse_diagonal(&[], 3, true, true, &mut out));
        assert_eq!(out, [1.; 2]);
        let min = f64::MIN_POSITIVE;
        assert!(inverse_diagonal(
            &[-min, 0., 0., 0., 1. / min],
            3,
            false,
            true,
            &mut out
        ));
        assert_eq!(out, [-1. / min, min]);
        for d in [
            0.,
            -0.,
            min / 2.,
            -min / 2.,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            assert!(!inverse_diagonal(&[d], 1, false, false, &mut out[..1]));
            assert!(!narrow_supported(1, &[d], 1));
        }
        assert!(inverse_diagonal(
            &[f64::MAX],
            1,
            false,
            false,
            &mut out[..1]
        ));
        assert!(!inverse_diagonal(
            &[f64::MAX],
            1,
            false,
            true,
            &mut out[..1]
        ));
        assert!(!narrow_supported(1, &[f64::MAX], 1));
    }

    #[test]
    fn packed_triangles_match_substitution_order() {
        for m in 1usize..=25 {
            let lda = m + 3;
            let a: Vec<_> = (1..=(m - 1) * lda + m).map(|x| x as f64).collect();
            let padded = m.div_ceil(8) * 8;
            let mut lower = vec![f64::NAN; padded * m];
            let mut upper = vec![f64::NAN; padded * (padded + 8) / 2];
            pack_lower(m, &a, lda, &mut lower);
            pack_upper_diagonal(m, &a, lda, &mut upper);
            let mut offset = 0;
            for first in (0..m).step_by(8) {
                let rows = 8.min(m - first);
                assert!(upper[offset..offset + first * 8].iter().all(|v| v.is_nan()));
                for p in 0..first + rows {
                    for lane in 0..8 {
                        let row = first + lane;
                        let expected = if row < m && row > p {
                            a[row * lda + p]
                        } else {
                            0.
                        };
                        assert_eq!(lower[first * m + p * 8 + lane], expected);
                        if p >= first {
                            let row = m - first - rows + lane;
                            let col = m - 1 - p;
                            let expected = if row < col { a[row * lda + col] } else { 0. };
                            assert_eq!(upper[offset + p * 8 + lane], expected);
                        }
                    }
                }
                offset += (first + 8) * 8;
            }
        }
    }
}
